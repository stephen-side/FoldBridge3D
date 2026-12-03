# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Drop-In VC3D / Community Production CLI (`foldbridge3d-vc3d`).

Takes any existing Volume Cartographer 3D (`VC3D`) `paths/<segment>/` `.tifxyz` folder
(`x.tif`, `y.tif`, `z.tif`, `meta.json`) plus a local or remote (`s3://` / `https://` /
`hf://`) OME-Zarr volume (`surface-m7` or raw CT), then:

1. **Detects internal tears & fold gaps** (missing columns, invalid vertex bands, or
   sudden 3D step discontinuities > 2.5x nominal mesh spacing).
2. **Bridges internal fold gaps** using FoldBridge3D's dipole-locked coupled axial Viterbi
   unwrapper, optionally stitching seamlessly into the distal stub when within tolerance.
3. **Auto-extends left/right segment edges** around high-curvature crush folds while
   preserving the user's original verified interior vertices.
4. **Resamples onto exact isotropic VC3D spacing** (`20.0 L0 vx`, `scale = [0.05, 0.05]`),
   validates **zero self-intersections**, canonical `(-1, -1, -1)` sentinels, and `meta.json`
   schema compatibility, and writes a ready-to-load VC3D `.tifxyz` folder.

Example:
    foldbridge3d-vc3d \\
        --segment scroll.volpkg/paths/20250831000000-w040 \\
        --volume s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \\
        --mode m7 \\
        --extend-left-cm 0.8 \\
        --extend-right-cm 0.8 \\
        --out scroll.volpkg/paths/20250831000000-w040_bridged
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Sequence

import httpx
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

from .core import (
    FoldBridgeConfig,
    calibrate_signed_dipole_template,
    compute_2d_sheet_tangent_field,
    march_coupled_viterbi_direction,
    render_fold_crossing_proof_png,
)
from .s3_zarr_streamer import OMEZarrStreamer
from .tifxyz_io import INVALID_SENTINEL, TifxyzSurface, load_tifxyz, save_tifxyz


# ---------------------------------------------------------------------------
# Data Models for Gap Detection & Geometry Validation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DetectedGap:
    """Describes an internal tear or severed fold gap in a VC3D `.tifxyz` grid."""

    kind: str  # "missing_band" or "step_tear"
    col_start: int  # inclusive first gap column (or left side of tear)
    col_end: int  # inclusive last gap column (or right side of tear)
    left_stub_col: int
    right_stub_col: int
    row_start: int
    row_end: int  # exclusive
    affected_rows: int
    median_gap_vx: float
    median_gap_um: float


@dataclass(frozen=True)
class SurfaceGapReport:
    """Summary of detected edges, internal gaps, and geometric tears in a `.tifxyz` mesh."""

    shape_hw: tuple[int, int]
    valid_fraction: float
    left_edge_col: int
    right_edge_col: int
    nominal_col_step_vx: float
    nominal_row_step_vx: float
    internal_gaps: tuple[DetectedGap, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "shape_hw": list(self.shape_hw),
            "valid_fraction": round(self.valid_fraction, 4),
            "left_edge_col": self.left_edge_col,
            "right_edge_col": self.right_edge_col,
            "nominal_col_step_vx": round(self.nominal_col_step_vx, 3),
            "nominal_row_step_vx": round(self.nominal_row_step_vx, 3),
            "internal_gaps": [asdict(g) for g in self.internal_gaps],
        }


@dataclass(frozen=True)
class GeometryValidationReport:
    """Strict VC3D / `vesuvius` geometry and metadata validation result."""

    passed: bool
    shape_hw: tuple[int, int]
    valid_vertices: int
    valid_quads: int
    valid_fraction: float
    expected_step_yx: tuple[float, float]
    median_row_step_vx: float
    median_col_step_vx: float
    row_spacing_ratio: float
    col_spacing_ratio: float
    anisotropy_ratio: float
    self_intersection_count: int
    nonlocal_collision_count: int
    noncanonical_invalid_count: int
    issues: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "shape_hw": list(self.shape_hw),
            "valid_vertices": self.valid_vertices,
            "valid_quads": self.valid_quads,
            "valid_fraction": round(self.valid_fraction, 4),
            "expected_step_yx": [round(self.expected_step_yx[0], 3), round(self.expected_step_yx[1], 3)],
            "median_row_step_vx": round(self.median_row_step_vx, 3),
            "median_col_step_vx": round(self.median_col_step_vx, 3),
            "row_spacing_ratio": round(self.row_spacing_ratio, 4),
            "col_spacing_ratio": round(self.col_spacing_ratio, 4),
            "anisotropy_ratio": round(self.anisotropy_ratio, 4),
            "self_intersection_count": self.self_intersection_count,
            "nonlocal_collision_count": self.nonlocal_collision_count,
            "noncanonical_invalid_count": self.noncanonical_invalid_count,
            "issues": list(self.issues),
        }


# ---------------------------------------------------------------------------
# 1. Surface Gap & Tear Detector
# ---------------------------------------------------------------------------


def detect_surface_gaps(
    surf: TifxyzSurface,
    *,
    voxel_size_um: float | None = None,
    min_col_valid_frac: float = 0.50,
    tear_jump_factor: float = 2.5,
) -> SurfaceGapReport:
    """Inspect a `.tifxyz` surface for severed fold gaps, missing column bands, and step tears."""
    h, w = surf.shape_hw
    vm = surf.valid_vertex_mask
    vum = float(voxel_size_um if voxel_size_um is not None else (surf.voxel_size_um or 9.362))
    exp_row_step, exp_col_step = surf.step_yx

    col_frac = vm.mean(axis=0)
    solid_cols = np.where(col_frac >= float(min_col_valid_frac))[0]
    if solid_cols.size == 0:
        valid_any = np.where(vm.any(axis=0))[0]
        left_edge = int(valid_any[0]) if valid_any.size else 0
        right_edge = int(valid_any[-1]) if valid_any.size else max(0, w - 1)
        return SurfaceGapReport(
            shape_hw=(h, w),
            valid_fraction=float(vm.mean()),
            left_edge_col=left_edge,
            right_edge_col=right_edge,
            nominal_col_step_vx=exp_col_step,
            nominal_row_step_vx=exp_row_step,
            internal_gaps=(),
        )

    left_edge = int(solid_cols[0])
    right_edge = int(solid_cols[-1])

    # Estimate actual median neighbor spacing on valid pairs
    c_ok = vm[:, :-1] & vm[:, 1:]
    if np.any(c_ok):
        c_dists = np.linalg.norm(
            surf.zyxs[:, 1:][c_ok].astype(np.float64) - surf.zyxs[:, :-1][c_ok].astype(np.float64),
            axis=-1,
        )
        med_col_step = float(np.median(c_dists))
    else:
        med_col_step = float(exp_col_step)

    r_ok = vm[:-1, :] & vm[1:, :]
    if np.any(r_ok):
        r_dists = np.linalg.norm(
            surf.zyxs[1:, :][r_ok].astype(np.float64) - surf.zyxs[:-1, :][r_ok].astype(np.float64),
            axis=-1,
        )
        med_row_step = float(np.median(r_dists))
    else:
        med_row_step = float(exp_row_step)

    gaps: list[DetectedGap] = []

    # (A) Missing-band gaps between solid_cols[k] and solid_cols[k + 1]
    for k in range(solid_cols.size - 1):
        c_left = int(solid_cols[k])
        c_right = int(solid_cols[k + 1])
        if c_right - c_left <= 1:
            continue
        both_ok = vm[:, c_left] & vm[:, c_right]
        rows = np.where(both_ok)[0]
        if rows.size < 3:
            continue
        p_l = surf.zyxs[rows, c_left].astype(np.float64)
        p_r = surf.zyxs[rows, c_right].astype(np.float64)
        gap_vx = float(np.median(np.linalg.norm(p_r - p_l, axis=-1)))
        gaps.append(
            DetectedGap(
                kind="missing_band",
                col_start=c_left + 1,
                col_end=c_right - 1,
                left_stub_col=c_left,
                right_stub_col=c_right,
                row_start=int(rows[0]),
                row_end=int(rows[-1]) + 1,
                affected_rows=int(rows.size),
                median_gap_vx=round(gap_vx, 2),
                median_gap_um=round(gap_vx * vum, 1),
            )
        )

    # (B) Adjacent-column geometric step tears (jump > tear_jump_factor * nominal col step)
    step_thresh = max(float(med_col_step), float(exp_col_step)) * float(tear_jump_factor)
    for c in range(left_edge, right_edge):
        both_ok = vm[:, c] & vm[:, c + 1]
        rows = np.where(both_ok)[0]
        if rows.size < 3:
            continue
        dists = np.linalg.norm(
            surf.zyxs[rows, c + 1].astype(np.float64) - surf.zyxs[rows, c].astype(np.float64),
            axis=-1,
        )
        med_d = float(np.median(dists))
        if med_d > step_thresh:
            gaps.append(
                DetectedGap(
                    kind="step_tear",
                    col_start=c,
                    col_end=c + 1,
                    left_stub_col=c,
                    right_stub_col=c + 1,
                    row_start=int(rows[0]),
                    row_end=int(rows[-1]) + 1,
                    affected_rows=int(rows.size),
                    median_gap_vx=round(med_d, 2),
                    median_gap_um=round(med_d * vum, 1),
                )
            )

    gaps.sort(key=lambda g: (g.left_stub_col, g.right_stub_col))
    return SurfaceGapReport(
        shape_hw=(h, w),
        valid_fraction=float(vm.mean()),
        left_edge_col=left_edge,
        right_edge_col=right_edge,
        nominal_col_step_vx=med_col_step,
        nominal_row_step_vx=med_row_step,
        internal_gaps=tuple(gaps),
    )


# ---------------------------------------------------------------------------
# 2. Geometry & VC3D Compatibility Validator
# ---------------------------------------------------------------------------


def _segments_intersect_2d(
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    p4: np.ndarray,
    eps: float = 1e-6,
) -> bool:
    """Exact 2D closed-interior proper segment-segment intersection test."""
    # Fast AABB reject
    if (
        max(p1[0], p2[0]) < min(p3[0], p4[0]) - eps
        or max(p3[0], p4[0]) < min(p1[0], p2[0]) - eps
        or max(p1[1], p2[1]) < min(p3[1], p4[1]) - eps
        or max(p3[1], p4[1]) < min(p1[1], p2[1]) - eps
    ):
        return False

    def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    o1 = _orient(p1, p2, p3)
    o2 = _orient(p1, p2, p4)
    o3 = _orient(p3, p4, p1)
    o4 = _orient(p3, p4, p2)
    if (o1 * o2 < -eps) and (o3 * o4 < -eps):
        return True

    def _on_seg(a: np.ndarray, b: np.ndarray, p: np.ndarray) -> bool:
        return (
            min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
            and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
        )

    if abs(o1) <= eps and _on_seg(p1, p2, p3):
        return True
    if abs(o2) <= eps and _on_seg(p1, p2, p4):
        return True
    if abs(o3) <= eps and _on_seg(p3, p4, p1):
        return True
    if abs(o4) <= eps and _on_seg(p3, p4, p2):
        return True
    return False


def count_polyline_self_intersections(surf: TifxyzSurface, *, max_rows_checked: int = 64) -> int:
    """Count 2D `(Y, X)` self-intersections along rows across non-adjacent segments `|i - j| >= 2`."""
    h, _ = surf.shape_hw
    vm = surf.valid_vertex_mask
    if h == 0:
        return 0
    row_indices = (
        np.arange(h, dtype=int)
        if h <= max_rows_checked
        else np.unique(np.linspace(0, h - 1, max_rows_checked).round().astype(int))
    )
    intersections = 0
    for r in row_indices:
        ok = vm[r]
        cols = np.where(ok)[0]
        if cols.size < 4:
            continue
        # Only form segments between consecutive valid columns (c, c+1)
        segs: list[tuple[np.ndarray, np.ndarray, int]] = []
        for c in cols[:-1]:
            if ok[c + 1]:
                segs.append((surf.zyxs[r, c, 1:], surf.zyxs[r, c + 1, 1:], int(c)))
        n_s = len(segs)
        for i in range(n_s):
            p1, p2, ci = segs[i]
            for j in range(i + 2, n_s):
                p3, p4, cj = segs[j]
                if cj <= ci + 1:
                    continue
                if _segments_intersect_2d(p1, p2, p3, p4):
                    intersections += 1
    return intersections


def count_nonlocal_3d_collisions(
    surf: TifxyzSurface,
    *,
    min_grid_manhattan_sep: int = 4,
    collision_dist_factor: float = 0.35,
    max_points: int = 12000,
) -> int:
    """Detect non-local 3D sheet self-collisions via `cKDTree`."""
    vm = surf.valid_vertex_mask
    rc = np.argwhere(vm)
    if rc.shape[0] < 8:
        return 0
    if rc.shape[0] > max_points:
        stride = max(1, rc.shape[0] // max_points)
        rc = rc[::stride]
    pts = surf.zyxs[rc[:, 0], rc[:, 1]].astype(np.float64)
    exp_step = float(min(surf.step_yx))
    radius = max(1.0, exp_step * float(collision_dist_factor))
    tree = cKDTree(pts)
    pairs = tree.query_pairs(r=radius, output_type="ndarray")
    if pairs.size == 0:
        return 0
    dr = np.abs(rc[pairs[:, 0], 0] - rc[pairs[:, 1], 0])
    dc = np.abs(rc[pairs[:, 0], 1] - rc[pairs[:, 1], 1])
    nonlocal_mask = (dr + dc) >= int(min_grid_manhattan_sep)
    return int(np.sum(nonlocal_mask))


def validate_tifxyz_geometry(
    surf: TifxyzSurface,
    *,
    spacing_tolerance: float = 0.15,
    max_anisotropy: float = 1.25,
    check_self_intersections: bool = True,
    surface_dir: Path | None = None,
) -> GeometryValidationReport:
    """Validate VC3D `.tifxyz` geometry, isotropic spacing, zero self-intersections, and `meta.json`."""
    issues: list[str] = []
    vm = surf.valid_vertex_mask
    n_valid = int(vm.sum())
    n_quads = int(surf.valid_quad_mask.sum())
    exp_row, exp_col = surf.step_yx

    # Check canonical (-1, -1, -1) invalid sentinels
    invalid = ~vm
    if np.any(invalid):
        inv_vals = surf.zyxs[invalid]
        is_canon = np.all(inv_vals == INVALID_SENTINEL, axis=-1)
        noncanon = int(np.sum(~is_canon))
    else:
        noncanon = 0
    if noncanon > 0:
        issues.append(f"{noncanon} invalid vertices are not canonical (-1, -1, -1)")

    if n_valid < 4 or n_quads < 1:
        issues.append(f"Surface has too few valid vertices/quads (vertices={n_valid}, quads={n_quads})")

    # Isotropic neighbor spacing check (matches VC3D `repair_tifxyz_spacing.py`)
    r_ok = vm[:-1, :] & vm[1:, :]
    c_ok = vm[:, :-1] & vm[:, 1:]
    med_row = (
        float(
            np.median(
                np.linalg.norm(
                    surf.zyxs[1:, :][r_ok].astype(np.float64) - surf.zyxs[:-1, :][r_ok].astype(np.float64),
                    axis=-1,
                )
            )
        )
        if np.any(r_ok)
        else 0.0
    )
    med_col = (
        float(
            np.median(
                np.linalg.norm(
                    surf.zyxs[:, 1:][c_ok].astype(np.float64) - surf.zyxs[:, :-1][c_ok].astype(np.float64),
                    axis=-1,
                )
            )
        )
        if np.any(c_ok)
        else 0.0
    )

    row_ratio = med_row / max(exp_row, 1e-6)
    col_ratio = med_col / max(exp_col, 1e-6)
    aniso = max(med_row, med_col) / max(min(med_row, med_col), 1e-6) if (med_row > 0 and med_col > 0) else 999.0

    if abs(row_ratio - 1.0) > float(spacing_tolerance):
        issues.append(
            f"Row spacing {med_row:.2f} vx deviates from expected {exp_row:.2f} vx (ratio={row_ratio:.3f})"
        )
    if abs(col_ratio - 1.0) > float(spacing_tolerance):
        issues.append(
            f"Col spacing {med_col:.2f} vx deviates from expected {exp_col:.2f} vx (ratio={col_ratio:.3f})"
        )
    if aniso > float(max_anisotropy):
        issues.append(f"Grid anisotropy {aniso:.3f} exceeds max {max_anisotropy:.2f}")

    n_self = 0
    n_coll = 0
    if check_self_intersections and n_valid >= 4:
        n_self = count_polyline_self_intersections(surf)
        n_coll = count_nonlocal_3d_collisions(surf)
        if n_self > 0:
            issues.append(f"Detected {n_self} 2D axial polyline self-intersection(s)")
        if n_coll > 0:
            issues.append(f"Detected {n_coll} non-local 3D sheet self-collision pair(s)")

    # Optional on-disk VC3D directory schema check
    if surface_dir is not None:
        root = Path(surface_dir)
        for req in ("x.tif", "y.tif", "z.tif", "meta.json"):
            if not (root / req).is_file():
                issues.append(f"Missing required VC3D file: {req}")
        meta_path = root / "meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            for key in ("uuid", "type", "format", "scale", "bbox"):
                if key not in meta:
                    issues.append(f"meta.json missing required VC3D key: {key!r}")
            if meta.get("format") != "tifxyz":
                issues.append(f"meta.json format={meta.get('format')!r} != 'tifxyz'")
            if meta.get("type") != "seg":
                issues.append(f"meta.json type={meta.get('type')!r} != 'seg'")

    return GeometryValidationReport(
        passed=(len(issues) == 0),
        shape_hw=surf.shape_hw,
        valid_vertices=n_valid,
        valid_quads=n_quads,
        valid_fraction=float(vm.mean()),
        expected_step_yx=(exp_row, exp_col),
        median_row_step_vx=med_row,
        median_col_step_vx=med_col,
        row_spacing_ratio=row_ratio,
        col_spacing_ratio=col_ratio,
        anisotropy_ratio=aniso,
        self_intersection_count=n_self,
        nonlocal_collision_count=n_coll,
        noncanonical_invalid_count=noncanon,
        issues=tuple(issues),
    )


# ---------------------------------------------------------------------------
# 3. OME-Zarr L1 Slice Streaming Helper (Supports Both Level-1 & Level-0 Fallback)
# ---------------------------------------------------------------------------


def stream_l1_axial_slices(
    volume_uri: str | Path,
    z_coords_l0: np.ndarray,
    y_l1_bounds: tuple[int, int],
    x_l1_bounds: tuple[int, int],
    *,
    client: httpx.Client | None = None,
) -> tuple[list[np.ndarray], tuple[int, int]]:
    """Stream axial 2D slices at L1 resolution from local or remote OME-Zarr (falls back to L0 2x2 downsample)."""
    y0_req, y1_req = int(y_l1_bounds[0]), int(y_l1_bounds[1])
    x0_req, x1_req = int(x_l1_bounds[0]), int(x_l1_bounds[1])

    with OMEZarrStreamer(
        volume_uri,
        max_subvolume_bytes=128 * 1024 * 1024,
        max_cache_bytes=512 * 1024 * 1024,
        client=client,
    ) as st:
        has_l1 = True
        try:
            sp1 = st.get_level_spec("1")
        except FileNotFoundError:
            has_l1 = False
            sp0 = st.get_level_spec("0")

        slices_l1: list[np.ndarray] = []
        if has_l1:
            vz, vy, vx = sp1.shape
            oy = max(0, y0_req)
            ey = min(vy, y1_req)
            ox = max(0, x0_req)
            ex = min(vx, x1_req)
            if ey <= oy or ex <= ox:
                raise ValueError(f"Empty L1 crop window y=[{oy},{ey}] x=[{ox},{ex}] for volume shape {sp1.shape}")
            for zv in z_coords_l0:
                zl1 = max(0, min(vz - 1, int(round((float(zv) - 0.5) * 0.5))))
                sub, _ = st.stream_subvolume(slice(zl1, zl1 + 1), slice(oy, ey), slice(ox, ex), level="1")
                slices_l1.append(sub[0].astype(np.float32))
            return slices_l1, (oy, ox)

        # Fallback: single-level L0 OME-Zarr -> exact center-aligned 2x2 block average in (Y, X)
        vz0, vy0, vx0 = sp0.shape
        vy1, vx1 = vy0 // 2, vx0 // 2
        oy = max(0, y0_req)
        ey = min(vy1, y1_req)
        ox = max(0, x0_req)
        ex = min(vx1, x1_req)
        if ey <= oy or ex <= ox:
            raise ValueError(f"Empty L0->L1 crop window y=[{oy},{ey}] x=[{ox},{ex}] for L0 shape {sp0.shape}")
        for zv in z_coords_l0:
            zl0 = max(0, min(vz0 - 1, int(round(float(zv)))))
            sub, _ = st.stream_subvolume(
                slice(zl0, zl0 + 1),
                slice(oy * 2, ey * 2),
                slice(ox * 2, ex * 2),
                level="0",
            )
            im0 = sub[0].astype(np.float32)
            im1 = 0.25 * (im0[0::2, 0::2] + im0[0::2, 1::2] + im0[1::2, 0::2] + im0[1::2, 1::2])
            slices_l1.append(im1.astype(np.float32))
        return slices_l1, (oy, ox)


# ---------------------------------------------------------------------------
# 4. Internal Gap Bridging & Boundary Edge Auto-Extension Engine
# ---------------------------------------------------------------------------


def _extract_stub_boundary_spine(
    surf: TifxyzSurface,
    col_idx: int,
    *,
    inward_sign: int,  # -1 if stub lies to the LEFT of col_idx, +1 if stub lies to the RIGHT
    row_indices: np.ndarray,
    tangent_span: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract `(z_l0, anchor_yx, outward_tangent_yx)` at a stub edge facing outward (`-inward_sign`)."""
    _, w = surf.shape_hw
    vm = surf.valid_vertex_mask
    z_out = np.full(row_indices.size, np.nan, dtype=np.float32)
    yx_out = np.full((row_indices.size, 2), np.nan, dtype=np.float32)
    tan_out = np.full((row_indices.size, 2), np.nan, dtype=np.float32)

    for idx, r in enumerate(row_indices):
        if not vm[r, col_idx]:
            continue
        p_edge = surf.zyxs[r, col_idx]
        # Walk inward by up to `tangent_span` columns to estimate outward tangent pointing AWAY from stub
        p_in = None
        for d in range(max(1, tangent_span), 0, -1):
            c_in = col_idx + inward_sign * d
            if 0 <= c_in < w and vm[r, c_in]:
                p_in = surf.zyxs[r, c_in]
                break
        if p_in is None:
            continue
        t_vec = (p_edge[1:] - p_in[1:]).astype(np.float32)
        nrm = float(np.hypot(t_vec[0], t_vec[1]))
        if nrm < 1e-4:
            continue
        z_out[idx] = float(p_edge[0])
        yx_out[idx] = p_edge[1:]
        tan_out[idx] = t_vec / nrm

    # Interpolate isolated missing rows along the spine if >= 3 valid rows exist
    ok = np.isfinite(z_out)
    if int(ok.sum()) < 3:
        raise ValueError(f"Stub edge col={col_idx} has fewer than 3 valid anchor rows ({int(ok.sum())})")
    if not np.all(ok):
        xs = np.arange(row_indices.size, dtype=np.float32)
        z_out = np.interp(xs, xs[ok], z_out[ok]).astype(np.float32)
        for ch in range(2):
            yx_out[:, ch] = np.interp(xs, xs[ok], yx_out[ok, ch]).astype(np.float32)
            tan_out[:, ch] = np.interp(xs, xs[ok], tan_out[ok, ch]).astype(np.float32)
        t_n = np.maximum(np.linalg.norm(tan_out, axis=1, keepdims=True), 1e-6)
        tan_out = (tan_out / t_n).astype(np.float32)
    return z_out, yx_out, tan_out


def _march_one_sided_from_spine(
    slices_l1: Sequence[np.ndarray],
    origin_l1_yx: tuple[int, int],
    z_l0: np.ndarray,
    anchor_l0_yx: np.ndarray,
    outward_tan_yx: np.ndarray,
    *,
    n_steps: int,
    cfg: FoldBridgeConfig,
    tensors: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run one-sided `+s` FoldBridge3D coupled Viterbi march along `outward_tan_yx`.

    Returns `(zyxs_l0 (M, n_steps+1, 3), local_l1_yx (M, n_steps+1, 2), valid_mask (M, n_steps+1))`.
    """
    oy_l1, ox_l1 = int(origin_l1_yx[0]), int(origin_l1_yx[1])
    anc_local = np.empty_like(anchor_l0_yx, dtype=np.float32)
    anc_local[:, 0] = (anchor_l0_yx[:, 0].astype(np.float32) - 0.5) * 0.5 - float(oy_l1)
    anc_local[:, 1] = (anchor_l0_yx[:, 1].astype(np.float32) - 0.5) * 0.5 - float(ox_l1)

    t_n = np.maximum(np.linalg.norm(outward_tan_yx, axis=1, keepdims=True), 1e-6)
    t_u = (outward_tan_yx / t_n).astype(np.float32)
    init_th = np.arctan2(t_u[:, 0], t_u[:, 1]).astype(np.float32)
    anc_nrm = np.stack([-t_u[:, 1], t_u[:, 0]], axis=-1).astype(np.float32)

    if float(cfg.snap_anchor_radius_l1) > 0.25:
        rad_s = float(cfg.snap_anchor_radius_l1)
        offs_s = np.arange(-rad_s, rad_s + 0.01, 0.5, dtype=np.float32)
        h_im, w_im = slices_l1[0].shape
        shifts = np.zeros(len(slices_l1), dtype=np.float32)
        for i, img in enumerate(slices_l1):
            qy = np.clip(anc_local[i, 0] + offs_s * anc_nrm[i, 0], 0, h_im - 1)
            qx = np.clip(anc_local[i, 1] + offs_s * anc_nrm[i, 1], 0, w_im - 1)
            prof = map_coordinates(img, [qy, qx], order=1, mode="nearest")
            sc = prof - 18.0 * (offs_s ** 2)
            shifts[i] = float(offs_s[int(np.argmax(sc))])
        if len(shifts) >= 5:
            shifts = gaussian_filter(shifts, sigma=1.2, mode="nearest")
        anc_local[:, 0] += shifts * anc_nrm[:, 0]
        anc_local[:, 1] += shifts * anc_nrm[:, 1]

    dipole_tpl, ref_ct = calibrate_signed_dipole_template(
        slices_l1, anc_local, anc_nrm, dipole_half_len=cfg.dipole_half_len_l1
    )
    t_fields = list(tensors) if tensors is not None else [compute_2d_sheet_tangent_field(im) for im in slices_l1]

    path_l1, _, ok = march_coupled_viterbi_direction(
        slices_l1,
        t_fields,
        anc_local,
        init_th,
        dipole_tpl,
        ref_ct,
        direction_sign=+1.0,
        n_steps=int(n_steps),
        cfg=cfg,
    )
    m, k_tot = ok.shape
    zyxs = np.full((m, k_tot, 3), INVALID_SENTINEL, dtype=np.float32)
    for i in range(m):
        ok_i = ok[i]
        if np.any(ok_i):
            zyxs[i, ok_i, 0] = float(z_l0[i])
            zyxs[i, ok_i, 1] = (path_l1[i, ok_i, 0] + float(oy_l1)) * 2.0 + 0.5
            zyxs[i, ok_i, 2] = (path_l1[i, ok_i, 1] + float(ox_l1)) * 2.0 + 0.5
    return zyxs, path_l1, ok


def _resample_wing_to_rows_and_spacing(
    wing_zyxs: np.ndarray,
    wing_ok: np.ndarray,
    sampled_rows: np.ndarray,
    total_rows: int,
    step_s_l0: float,
    target_col_step_vx: float,
    *,
    reverse_cols: bool = False,
) -> np.ndarray:
    """Resample a traced wing `(M_sub, W_steps, 3)` onto `(total_rows, W_cols, 3)` at exact `target_col_step_vx`."""
    # Exclude col 0 (which duplicates the stub boundary column)
    w_zyx = wing_zyxs[:, 1:, :]
    w_ok = wing_ok[:, 1:]
    if w_zyx.shape[1] == 0 or not np.any(w_ok):
        return np.empty((total_rows, 0, 3), dtype=np.float32)

    # Trim trailing columns with < 25% valid rows
    col_valid_frac = w_ok.mean(axis=0)
    last_good = int(np.max(np.where(col_valid_frac >= 0.25)[0])) if np.any(col_valid_frac >= 0.25) else -1
    if last_good < 0:
        return np.empty((total_rows, 0, 3), dtype=np.float32)
    w_zyx = w_zyx[:, : last_good + 1, :]
    w_ok = w_ok[:, : last_good + 1]

    # Measure actual median step along columns
    c_ok = w_ok[:, :-1] & w_ok[:, 1:]
    if np.any(c_ok):
        eff_step_s = float(
            np.median(
                np.linalg.norm(
                    w_zyx[:, 1:][c_ok].astype(np.float64) - w_zyx[:, :-1][c_ok].astype(np.float64),
                    axis=-1,
                )
            )
        )
    else:
        eff_step_s = float(step_s_l0)

    n_steps_traced = w_zyx.shape[1]
    total_arc = n_steps_traced * max(eff_step_s, 1e-3)
    n_out_cols = max(1, int(round(total_arc / max(float(target_col_step_vx), 1.0))))

    # Interpolate along sampled rows -> full rows `[sampled_rows[0] .. sampled_rows[-1]]`
    r_min, r_max = int(sampled_rows[0]), int(sampled_rows[-1])
    out = np.full((total_rows, n_out_cols, 3), INVALID_SENTINEL, dtype=np.float32)

    # First interpolate along columns to n_out_cols
    src_s = np.arange(1, n_steps_traced + 1, dtype=np.float64) * eff_step_s
    dst_s = np.arange(1, n_out_cols + 1, dtype=np.float64) * (total_arc / float(n_out_cols))

    m_sub = w_zyx.shape[0]
    col_interp = np.full((m_sub, n_out_cols, 3), np.nan, dtype=np.float64)
    col_ok = np.zeros((m_sub, n_out_cols), dtype=bool)
    for i in range(m_sub):
        ok_i = w_ok[i]
        if int(ok_i.sum()) < 2:
            continue
        s_valid = src_s[ok_i]
        max_s = float(s_valid[-1])
        in_span = dst_s <= max_s + 1e-3
        if not np.any(in_span):
            continue
        for ch in range(3):
            col_interp[i, in_span, ch] = np.interp(dst_s[in_span], s_valid, w_zyx[i, ok_i, ch])
        col_ok[i, in_span] = True

    # Now interpolate vertically from `sampled_rows` to every integer row in `[r_min .. r_max]`
    full_rows = np.arange(r_min, r_max + 1, dtype=np.float64)
    src_rows = sampled_rows.astype(np.float64)
    for c in range(n_out_cols):
        ok_c = col_ok[:, c]
        if int(ok_c.sum()) < 2:
            continue
        r_valid = src_rows[ok_c]
        r_lo, r_hi = float(r_valid[0]), float(r_valid[-1])
        in_r = (full_rows >= r_lo - 1e-6) & (full_rows <= r_hi + 1e-6)
        if not np.any(in_r):
            continue
        target_r_idx = np.arange(r_min, r_max + 1, dtype=int)[in_r]
        for ch in range(3):
            out[target_r_idx, c, ch] = np.interp(full_rows[in_r], r_valid, col_interp[ok_c, c, ch]).astype(np.float32)

    if reverse_cols:
        out = out[:, ::-1, :].copy()
    return out


def _resample_surface_isotropic(
    surf: TifxyzSurface,
    *,
    target_spacing_vx: float = 20.0,
) -> TifxyzSurface:
    """Ensure a `TifxyzSurface` has exact isotropic `target_spacing_vx` spacing along both axes."""
    h, w = surf.shape_hw
    vm = surf.valid_vertex_mask
    spacing = max(1.0, float(target_spacing_vx))

    r_ok = vm[:-1, :] & vm[1:, :]
    c_ok = vm[:, :-1] & vm[:, 1:]
    med_r = (
        float(
            np.median(
                np.linalg.norm(
                    surf.zyxs[1:, :][r_ok].astype(np.float64) - surf.zyxs[:-1, :][r_ok].astype(np.float64),
                    axis=-1,
                )
            )
        )
        if np.any(r_ok)
        else spacing
    )
    med_c = (
        float(
            np.median(
                np.linalg.norm(
                    surf.zyxs[:, 1:][c_ok].astype(np.float64) - surf.zyxs[:, :-1][c_ok].astype(np.float64),
                    axis=-1,
                )
            )
        )
        if np.any(c_ok)
        else spacing
    )
    recip = 1.0 / spacing
    if abs(med_r / spacing - 1.0) <= 0.04 and abs(med_c / spacing - 1.0) <= 0.04 and surf.scale_yx == (recip, recip):
        out = TifxyzSurface(
            zyxs=surf.zyxs.copy(),
            scale_yx=(recip, recip),
            uuid=surf.uuid,
            source=surf.source,
            voxel_size_um=surf.voxel_size_um,
            grid_orientation=surf.grid_orientation,
            surface_orientation=surf.surface_orientation,
            extra_meta=dict(surf.extra_meta),
        )
        out.canonicalize_invalid_inplace()
        return out

    new_h = max(4, int(round((h - 1) * med_r / spacing)) + 1)
    new_w = max(4, int(round((w - 1) * med_c / spacing)) + 1)
    u_lin = np.linspace(0.0, float(h - 1), new_h, dtype=np.float64)
    v_lin = np.linspace(0.0, float(w - 1), new_w, dtype=np.float64)
    ug, vg = np.meshgrid(u_lin, v_lin, indexing="ij")
    pts = np.stack([ug, vg], axis=0)

    vm_up = map_coordinates(vm.astype(np.float64), pts, order=1, mode="nearest") >= 0.999
    safe = surf.zyxs.astype(np.float64).copy()
    if np.any(~vm) and np.any(vm):
        safe[~vm] = np.median(safe[vm], axis=0)
    out_zyx = np.stack(
        [map_coordinates(safe[..., ch], pts, order=1, mode="nearest").astype(np.float32) for ch in range(3)],
        axis=-1,
    )
    out_zyx[~vm_up] = INVALID_SENTINEL

    out = TifxyzSurface(
        zyxs=out_zyx,
        scale_yx=(recip, recip),
        uuid=surf.uuid,
        source=surf.source,
        voxel_size_um=surf.voxel_size_um,
        grid_orientation=surf.grid_orientation,
        surface_orientation=surf.surface_orientation,
        extra_meta=dict(surf.extra_meta),
    )
    out.canonicalize_invalid_inplace()
    return out


def bridge_and_extend_vc3d_segment(
    segment_dir: str | Path,
    volume_uri: str | Path,
    out_dir: str | Path,
    *,
    mode: str = "m7",
    voxel_size_um: float | None = None,
    action: str = "auto",  # "auto", "bridge", "extend"
    extend_left_cm: float = 0.0,
    extend_right_cm: float = 0.0,
    step_ds_l1: float = 3.0,
    row_stride: int = 2,
    target_spacing_vx: float = 20.0,
    max_stitch_dist_vx: float = 14.0,
    crop_pad_l1: int = 160,
    out_uuid: str | None = None,
    proof_png: Path | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """End-to-end VC3D segment repair: detect tears/gaps, bridge them, auto-extend edges, validate, and export."""
    t0 = time.monotonic()
    seg_path = Path(segment_dir).resolve()
    out_path = Path(out_dir).resolve()
    surf = load_tifxyz(seg_path)
    vum = float(voxel_size_um if voxel_size_um is not None else (surf.voxel_size_um or 9.362))
    gap_report = detect_surface_gaps(surf, voxel_size_um=vum)

    h, w = surf.shape_hw
    vm = surf.valid_vertex_mask
    step_l0 = float(step_ds_l1) * 2.0
    spacing = max(1.0, float(target_spacing_vx))

    def _make_cfg(n_steps: int) -> FoldBridgeConfig:
        if mode == "m7":
            return FoldBridgeConfig.for_surface_m7(
                max_steps_left=n_steps, max_steps_right=n_steps, step_ds_l1=step_ds_l1
            )
        return FoldBridgeConfig(max_steps_left=n_steps, max_steps_right=n_steps, step_ds_l1=step_ds_l1)

    bridged_gaps_info: list[dict[str, Any]] = []
    working_zyxs = surf.zyxs.copy()

    # Keep track of last traced slices/path for optional proof PNG
    last_proof_data: tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray, int] | None = None

    do_bridge = action in ("auto", "bridge") and len(gap_report.internal_gaps) > 0
    do_extend = action in ("auto", "extend") and (extend_left_cm > 0.0 or extend_right_cm > 0.0)

    # --- Phase A: Bridge internal fold gaps & tears ---
    if do_bridge:
        # Process gaps from right to left so column insertions (for step tears) don't shift earlier indices
        for gap in reversed(gap_report.internal_gaps):
            r_idx = np.arange(gap.row_start, gap.row_end, max(1, int(row_stride)), dtype=int)
            if r_idx.size < 3:
                r_idx = np.arange(gap.row_start, gap.row_end, 1, dtype=int)
            if r_idx.size < 3:
                bridged_gaps_info.append({**asdict(gap), "bridged": False, "reason": "too_few_rows"})
                continue

            z_l0, anc_yx, out_tan = _extract_stub_boundary_spine(
                surf, gap.left_stub_col, inward_sign=-1, row_indices=r_idx
            )
            dst_yx = surf.zyxs[r_idx, gap.right_stub_col, 1:].astype(np.float32)
            dst_ok = vm[r_idx, gap.right_stub_col]

            # Allow extra arc-length slack (2.2x chord) for curved crush folds
            n_steps = max(4, int(math.ceil((gap.median_gap_vx * 2.2) / step_l0)) + 4)
            cfg = _make_cfg(n_steps)

            pts_all = np.vstack([anc_yx, dst_yx[dst_ok]])
            y_l1_pts = (pts_all[:, 0] - 0.5) * 0.5
            x_l1_pts = (pts_all[:, 1] - 0.5) * 0.5
            pad = max(int(crop_pad_l1), int(round(n_steps * float(step_ds_l1) * 1.2)) + 48)
            slices_l1, origin_l1 = stream_l1_axial_slices(
                volume_uri,
                z_l0,
                (int(np.floor(y_l1_pts.min())) - pad, int(np.ceil(y_l1_pts.max())) + pad),
                (int(np.floor(x_l1_pts.min())) - pad, int(np.ceil(x_l1_pts.max())) + pad),
                client=client,
            )

            zyx_tr, path_l1, ok_tr = _march_one_sided_from_spine(
                slices_l1, origin_l1, z_l0, anc_yx, out_tan, n_steps=n_steps, cfg=cfg
            )
            last_proof_data = (slices_l1, z_l0, path_l1, ok_tr, 0)

            # Find closest landing step to the distal right stub per slice
            land_errs: list[float] = []
            land_steps: list[int] = []
            for i in range(r_idx.size):
                if not dst_ok[i] or not np.any(ok_tr[i, 1:]):
                    continue
                valid_steps = np.where(ok_tr[i, 1:])[0] + 1
                dists_i = np.linalg.norm(zyx_tr[i, valid_steps, 1:] - dst_yx[i][None, :], axis=-1)
                best_k = int(np.argmin(dists_i))
                land_errs.append(float(dists_i[best_k]))
                land_steps.append(int(valid_steps[best_k]))

            med_land_err = float(np.median(land_errs)) if land_errs else 999.0
            if med_land_err > float(max_stitch_dist_vx) or not land_steps:
                bridged_gaps_info.append(
                    {
                        **asdict(gap),
                        "bridged": False,
                        "median_landing_err_vx": round(med_land_err, 2),
                        "reason": "landing_exceeds_max_stitch_dist",
                    }
                )
                continue

            # Determine number of interior columns needed to span the bridge at exact isotropic spacing
            med_arc_vx = float(np.median(land_steps)) * step_l0
            n_fill = max(1, int(round(med_arc_vx / spacing)) - 1)

            # Build smoothly stitched interior columns per sampled row, then interpolate along Z rows
            m_sub = r_idx.size
            bridge_sub = np.full((m_sub, n_fill, 3), np.nan, dtype=np.float64)
            bridge_ok = np.zeros((m_sub, n_fill), dtype=bool)
            for i in range(m_sub):
                if not dst_ok[i] or not np.any(ok_tr[i, 1:]):
                    continue
                valid_steps = np.where(ok_tr[i, 1:])[0] + 1
                dists_i = np.linalg.norm(zyx_tr[i, valid_steps, 1:] - dst_yx[i][None, :], axis=-1)
                best_s = int(valid_steps[int(np.argmin(dists_i))])
                if best_s < 1:
                    continue
                curve = zyx_tr[i, : best_s + 1, :].astype(np.float64)
                # Smoothly close any sub-voxel residual seam at the distal endpoint using cubic Hermite ramp
                p_end_target = np.array([z_l0[i], dst_yx[i, 0], dst_yx[i, 1]], dtype=np.float64)
                residual = p_end_target - curve[-1]
                t_norm = np.linspace(0.0, 1.0, curve.shape[0], dtype=np.float64)
                ramp = (3.0 * t_norm * t_norm - 2.0 * t_norm * t_norm * t_norm)[:, None]
                curve = curve + ramp * residual[None, :]

                seg_lens = np.linalg.norm(np.diff(curve, axis=0), axis=-1)
                cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
                if cum_s[-1] < 1e-4:
                    continue
                q_s = np.linspace(0.0, cum_s[-1], n_fill + 2, dtype=np.float64)[1:-1]
                for ch in range(3):
                    bridge_sub[i, :, ch] = np.interp(q_s, cum_s, curve[:, ch])
                bridge_ok[i, :] = True

            # Interpolate filled columns vertically across `[gap.row_start .. gap.row_end)`
            fill_block = np.full((working_zyxs.shape[0], n_fill, 3), INVALID_SENTINEL, dtype=np.float32)
            full_r = np.arange(gap.row_start, gap.row_end, dtype=np.float64)
            src_r = r_idx.astype(np.float64)
            for c_loc in range(n_fill):
                ok_c = bridge_ok[:, c_loc]
                if int(ok_c.sum()) < 2:
                    continue
                rv = src_r[ok_c]
                in_r = (full_r >= rv[0] - 1e-6) & (full_r <= rv[-1] + 1e-6)
                rr_dst = np.arange(gap.row_start, gap.row_end, dtype=int)[in_r]
                for ch in range(3):
                    fill_block[rr_dst, c_loc, ch] = np.interp(
                        full_r[in_r], rv, bridge_sub[ok_c, c_loc, ch]
                    ).astype(np.float32)

            working_zyxs = np.concatenate(
                [working_zyxs[:, : gap.left_stub_col + 1, :], fill_block, working_zyxs[:, gap.right_stub_col :, :]],
                axis=1,
            )

            bridged_gaps_info.append(
                {
                    **asdict(gap),
                    "bridged": True,
                    "filled_columns": int(n_fill),
                    "median_landing_err_vx": round(med_land_err, 2),
                    "median_landing_err_um": round(med_land_err * vum, 1),
                }
            )

    # Rebuild intermediate surface after internal bridging
    mid_surf = TifxyzSurface(
        zyxs=working_zyxs,
        scale_yx=surf.scale_yx,
        uuid=out_uuid or f"{surf.uuid}_bridged",
        source="foldbridge3d-vc3d",
        voxel_size_um=vum,
        grid_orientation=surf.grid_orientation,
        surface_orientation=surf.surface_orientation,
        extra_meta=dict(surf.extra_meta),
    )
    mid_surf.canonicalize_invalid_inplace()

    # --- Phase B: Auto-extend left and/or right edges across crush folds ---
    left_wing = np.empty((mid_surf.shape_hw[0], 0, 3), dtype=np.float32)
    right_wing = np.empty((mid_surf.shape_hw[0], 0, 3), dtype=np.float32)
    extension_info: dict[str, Any] = {"left_cols_added": 0, "right_cols_added": 0}

    if do_extend:
        mid_gaps = detect_surface_gaps(mid_surf, voxel_size_um=vum)
        h_m, _ = mid_surf.shape_hw
        vm_m = mid_surf.valid_vertex_mask
        all_rows_left = np.where(vm_m[:, mid_gaps.left_edge_col])[0]
        all_rows_right = np.where(vm_m[:, mid_gaps.right_edge_col])[0]

        for side, ext_cm, edge_col, inward_sign, valid_rows in (
            ("left", float(extend_left_cm), mid_gaps.left_edge_col, +1, all_rows_left),
            ("right", float(extend_right_cm), mid_gaps.right_edge_col, -1, all_rows_right),
        ):
            if ext_cm <= 0.0 or valid_rows.size < 3:
                continue
            r_lo, r_hi = int(valid_rows[0]), int(valid_rows[-1]) + 1
            r_idx = np.arange(r_lo, r_hi, max(1, int(row_stride)), dtype=int)
            if r_idx[-1] != r_hi - 1:
                r_idx = np.append(r_idx, r_hi - 1)
            if r_idx.size < 3:
                r_idx = valid_rows

            z_l0, anc_yx, out_tan = _extract_stub_boundary_spine(
                mid_surf, edge_col, inward_sign=inward_sign, row_indices=r_idx
            )
            n_steps = max(2, int(round((ext_cm * 10000.0 / vum) / step_l0)))
            cfg = _make_cfg(n_steps)
            y_l1_anc = (anc_yx[:, 0] - 0.5) * 0.5
            x_l1_anc = (anc_yx[:, 1] - 0.5) * 0.5
            pad = max(int(crop_pad_l1), int(round(n_steps * float(step_ds_l1) * 0.95)) + 64)
            slices_l1, origin_l1 = stream_l1_axial_slices(
                volume_uri,
                z_l0,
                (int(np.floor(y_l1_anc.min())) - pad, int(np.ceil(y_l1_anc.max())) + pad),
                (int(np.floor(x_l1_anc.min())) - pad, int(np.ceil(x_l1_anc.max())) + pad),
                client=client,
            )
            zyx_tr, path_l1, ok_tr = _march_one_sided_from_spine(
                slices_l1, origin_l1, z_l0, anc_yx, out_tan, n_steps=n_steps, cfg=cfg
            )
            last_proof_data = (slices_l1, z_l0, path_l1, ok_tr, 0)
            wing = _resample_wing_to_rows_and_spacing(
                zyx_tr,
                ok_tr,
                r_idx,
                h_m,
                step_l0,
                mid_gaps.nominal_col_step_vx,
                reverse_cols=(side == "left"),
            )
            if side == "left":
                left_wing = wing
                extension_info["left_cols_added"] = int(wing.shape[1])
            else:
                right_wing = wing
                extension_info["right_cols_added"] = int(wing.shape[1])

    stitched_zyxs = np.concatenate([left_wing, mid_surf.zyxs, right_wing], axis=1)
    stitched_surf = TifxyzSurface(
        zyxs=stitched_zyxs,
        scale_yx=mid_surf.scale_yx,
        uuid=out_uuid or f"{surf.uuid}_foldbridge3d",
        source="foldbridge3d-vc3d",
        voxel_size_um=vum,
        grid_orientation=surf.grid_orientation,
        surface_orientation=surf.surface_orientation,
        extra_meta={
            **dict(surf.extra_meta),
            "parent_uuid": surf.uuid,
            "foldbridge3d_version": "3.1.0",
            "foldbridge3d_mode": mode,
        },
    )
    stitched_surf.canonicalize_invalid_inplace()

    # Enforce exact isotropic spacing (default 20.0 L0 vx -> scale=[0.05, 0.05])
    final_surf = _resample_surface_isotropic(stitched_surf, target_spacing_vx=spacing)
    save_tifxyz(final_surf, out_path)

    # Preserve VC3D auxiliary files (e.g., corrections.json) when present on input segment
    corr_src = seg_path / "corrections.json"
    if corr_src.is_file():
        shutil.copy2(corr_src, out_path / "corrections.json")

    val_report = validate_tifxyz_geometry(final_surf, surface_dir=out_path)

    if proof_png is not None and last_proof_data is not None:
        sl_p, z_p, pl_p, ok_p, anc_c = last_proof_data
        m_p = len(sl_p)
        if m_p >= 6:
            sample_idxs = None
        else:
            sample_idxs = [min(m_p - 1, int(round(f * (m_p - 1)))) for f in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)]
        render_fold_crossing_proof_png(
            sl_p, z_p, pl_p, ok_p, anc_c, Path(proof_png), sample_indices=sample_idxs
        )

    return {
        "input_segment": str(seg_path),
        "output_segment": str(out_path),
        "mode": mode,
        "action": action,
        "voxel_size_um": vum,
        "input_gap_report": gap_report.to_dict(),
        "bridged_gaps": bridged_gaps_info,
        "extension": extension_info,
        "validation": val_report.to_dict(),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }


# ---------------------------------------------------------------------------
# 5. CLI Entrypoint (`foldbridge3d-vc3d`)
# ---------------------------------------------------------------------------


def build_vc3d_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="foldbridge3d-vc3d",
        description=(
            "Drop-in VC3D segment fold-gap bridger, auto-extender, and geometry validator (.tifxyz)."
        ),
    )
    ap.add_argument(
        "--segment",
        type=Path,
        required=True,
        help="Input VC3D .tifxyz segment directory (containing x.tif, y.tif, z.tif, meta.json).",
    )
    ap.add_argument(
        "--volume",
        type=str,
        default=None,
        help="Local OME-Zarr directory or remote s3:///https:///hf:// OME-Zarr URI (required unless --validate-only).",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output VC3D-compatible .tifxyz directory (default: <segment>_foldbridge3d).",
    )
    ap.add_argument(
        "--mode",
        choices=("m7", "ct"),
        default="m7",
        help="Volume signal mode: 'm7' (surface-m7 probability, default) or 'ct' (raw CT).",
    )
    ap.add_argument(
        "--action",
        choices=("auto", "bridge", "extend"),
        default="auto",
        help="Workflow mode: 'auto' (bridge internal tears + extend edges), 'bridge', or 'extend'.",
    )
    ap.add_argument(
        "--voxel-um",
        type=float,
        default=None,
        help="Override Level-0 voxel size in microns (defaults to meta.json voxel_size_um or 9.362).",
    )
    ap.add_argument("--extend-left-cm", type=float, default=0.0, help="Arc-length to auto-extend left edge (cm).")
    ap.add_argument("--extend-right-cm", type=float, default=0.0, help="Arc-length to auto-extend right edge (cm).")
    ap.add_argument("--step-ds-l1", type=float, default=3.0, help="Marching step in L1 voxels (default: 3.0 = 6 L0 vx).")
    ap.add_argument("--row-stride", type=int, default=2, help="Vertical row stride along seed Z rows (default: 2).")
    ap.add_argument(
        "--target-spacing-vx",
        type=float,
        default=20.0,
        help="Target isotropic L0 mesh spacing in voxels (default: 20.0 -> VC3D scale=[0.05, 0.05]).",
    )
    ap.add_argument(
        "--max-stitch-dist-vx",
        type=float,
        default=14.0,
        help="Max distal stub landing error (L0 vx) to accept an internal gap bridge (default: 14.0).",
    )
    ap.add_argument("--crop-pad-l1", type=int, default=160, help="L1 XY crop padding around anchor spines.")
    ap.add_argument("--uuid", type=str, default=None, help="Optional UUID written to output meta.json.")
    ap.add_argument("--proof-png", type=Path, default=None, help="Optional multi-Z axial proof PNG path.")
    ap.add_argument("--report-json", type=Path, default=None, help="Optional JSON summary report path.")
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help="Only inspect gaps and validate VC3D geometry/meta.json of --segment without modifying it.",
    )
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_vc3d_arg_parser().parse_args(argv)
    if args.validate_only:
        surf = load_tifxyz(args.segment)
        gap_rep = detect_surface_gaps(surf, voxel_size_um=args.voxel_um)
        val_rep = validate_tifxyz_geometry(surf, surface_dir=args.segment)
        out_obj = {
            "segment": str(args.segment),
            "gap_report": gap_rep.to_dict(),
            "validation": val_rep.to_dict(),
        }
        if args.report_json is not None:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(json.dumps(out_obj, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out_obj, indent=2), flush=True)
        return 0 if val_rep.passed else 2

    if not args.volume:
        raise SystemExit("error: --volume is required unless --validate-only is specified")

    out_dir = args.out or args.segment.parent / f"{args.segment.name}_foldbridge3d"
    result = bridge_and_extend_vc3d_segment(
        segment_dir=args.segment,
        volume_uri=args.volume,
        out_dir=out_dir,
        mode=args.mode,
        voxel_size_um=args.voxel_um,
        action=args.action,
        extend_left_cm=args.extend_left_cm,
        extend_right_cm=args.extend_right_cm,
        step_ds_l1=args.step_ds_l1,
        row_stride=args.row_stride,
        target_spacing_vx=args.target_spacing_vx,
        max_stitch_dist_vx=args.max_stitch_dist_vx,
        crop_pad_l1=args.crop_pad_l1,
        out_uuid=args.uuid,
        proof_png=args.proof_png,
    )
    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("[foldbridge3d-vc3d] COMPLETE:", json.dumps(result, indent=2), flush=True)
    return 0 if result["validation"]["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
