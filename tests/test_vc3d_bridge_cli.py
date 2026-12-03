# SPDX-License-Identifier: MIT
"""Comprehensive unit & end-to-end tests for VC3D CLI, local Zarr streaming, gap bridging, and validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from foldbridge3d import (
    FoldBridgeConfig,
    INVALID_SENTINEL,
    OMEZarrStreamer,
    TifxyzSurface,
    bridge_and_extend_vc3d_segment,
    detect_surface_gaps,
    load_tifxyz,
    run_foldbridge_on_slices,
    save_tifxyz,
    validate_tifxyz_geometry,
)
from foldbridge3d.s3_zarr_streamer import normalize_zarr_url
from foldbridge3d.vc3d_bridge_cli import main as vc3d_cli_main


def _write_local_zarr_v2(root: Path, arr_l0: np.ndarray, *, include_l1: bool = True) -> Path:
    """Create a minimal uncompressed local OME-Zarr v2 directory for offline CPU tests."""
    root.mkdir(parents=True, exist_ok=True)
    (root / ".zgroup").write_text(json.dumps({"zarr_format": 2}), encoding="utf-8")

    def _write_level(lvl_name: str, data: np.ndarray) -> None:
        lvl_dir = root / lvl_name
        lvl_dir.mkdir(parents=True, exist_ok=True)
        arr_u8 = np.ascontiguousarray(data, dtype=np.uint8)
        zmeta = {
            "zarr_format": 2,
            "shape": list(arr_u8.shape),
            "chunks": list(arr_u8.shape),
            "dtype": "|u1",
            "compressor": None,
            "fill_value": 0,
            "order": "C",
            "dimension_separator": "/",
        }
        (lvl_dir / ".zarray").write_text(json.dumps(zmeta), encoding="utf-8")
        chunk_path = lvl_dir / "0" / "0" / "0"
        chunk_path.parent.mkdir(parents=True, exist_ok=True)
        chunk_path.write_bytes(arr_u8.tobytes())

    _write_level("0", arr_l0)
    if include_l1:
        z0, y0, x0 = arr_l0.shape
        l1 = arr_l0[: (z0 // 2) * 2 : 2, : (y0 // 2) * 2 : 2, : (x0 // 2) * 2 : 2]
        _write_level("1", l1)
    return root


def _make_synthetic_curved_fold_volume_and_gt(
    *,
    z_size_l0: int = 240,
    y_size_l0: int = 280,
    x_size_l0: int = 360,
    mode: str = "m7",
    tilt_y_per_z: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a synthetic 3D curved papyrus fold volume (L0) + exact isotropic 20 vx GT grid."""
    # Parameterize a smooth curved fold across X=[40..320], bending cleanly in Y
    s_dense = np.linspace(-135.0, 135.0, 1400, dtype=np.float64)
    x_c = 180.0 + 0.92 * s_dense
    y_c = 135.0 + 42.0 * np.tanh(s_dense / 48.0)

    # Compute exact arc-length spacing along the curve
    seg_len = np.hypot(np.diff(x_c), np.diff(y_c))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_arc = float(cum_s[-1])

    # Build L0 2D signed distance field for the base slice
    yy, xx = np.meshgrid(np.arange(y_size_l0, dtype=np.float32), np.arange(x_size_l0, dtype=np.float32), indexing="ij")
    tx, ty = np.gradient(x_c), np.gradient(y_c)
    tn = np.maximum(np.hypot(tx, ty), 1e-6)
    nx, ny = (ty / tn).astype(np.float32), (-tx / tn).astype(np.float32)

    dist_min = np.full((y_size_l0, x_size_l0), 1e9, dtype=np.float32)
    sdist = np.zeros((y_size_l0, x_size_l0), dtype=np.float32)
    for k in range(0, s_dense.size, 4):
        d2 = (yy - float(y_c[k])) ** 2 + (xx - float(x_c[k])) ** 2
        better = d2 < dist_min
        dist_min[better] = d2[better]
        sdist[better] = (yy[better] - float(y_c[k])) * ny[k] + (xx[better] - float(x_c[k])) * nx[k]

    def _render_slice(sd: np.ndarray) -> np.ndarray:
        if mode == "m7":
            # Target sheet ridge + competing adjacent wrap 20 L0 vx away
            im = 245.0 * np.exp(-0.5 * (sd / 2.2) ** 2) + 235.0 * np.exp(-0.5 * ((sd + 22.0) / 2.2) ** 2)
        else:
            # Asymmetric air/papyrus dipole + competing adjacent wrap 22 L0 vx away
            im = (
                95.0
                - 62.0 * np.exp(-0.5 * ((sd + 4.4) / 2.2) ** 2)
                + 68.0 * np.exp(-0.5 * ((sd - 1.8) / 2.4) ** 2)
                + 62.0 * np.exp(-0.5 * ((sd + 20.0) / 2.4) ** 2)
            )
        return np.clip(np.rint(im), 0, 255).astype(np.uint8)

    vol = np.zeros((z_size_l0, y_size_l0, x_size_l0), dtype=np.uint8)
    z_mid = z_size_l0 * 0.5
    if abs(tilt_y_per_z) < 1e-6:
        base_img = _render_slice(sdist)
        vol[:] = base_img[None, :, :]
    else:
        for zi in range(z_size_l0):
            shift = int(round((zi - z_mid) * tilt_y_per_z))
            shifted_sd = np.roll(sdist, shift, axis=0)
            vol[zi] = _render_slice(shifted_sd)

    # Build exact 20.0 L0 vx isotropic GT surface mesh (Z rows spaced by 20 vx, S cols spaced by 20 vx)
    z_rows = np.arange(30.0, float(z_size_l0 - 30), 20.0, dtype=np.float64)
    n_cols = max(6, int(round(total_arc / 20.0)) + 1)
    q_s = np.linspace(0.0, total_arc, n_cols, dtype=np.float64)
    gt_x = np.interp(q_s, cum_s, x_c)
    gt_y = np.interp(q_s, cum_s, y_c)

    zyxs = np.zeros((z_rows.size, n_cols, 3), dtype=np.float32)
    for r, zv in enumerate(z_rows):
        zyxs[r, :, 0] = float(zv)
        zyxs[r, :, 1] = (gt_y + (zv - z_mid) * tilt_y_per_z).astype(np.float32)
        zyxs[r, :, 2] = gt_x.astype(np.float32)

    return vol, zyxs, np.column_stack([y_c, x_c]).astype(np.float32)


def test_normalize_zarr_url_and_local_zarr_streaming(tmp_path: Path) -> None:
    # Regression test: arbitrary S3/HTTPS/HF URLs must not raise NameError
    url_s3 = normalize_zarr_url("s3://vesuvius-challenge-open-data/PHerc0139/volumes/test.zarr")
    assert url_s3 == "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/volumes/test.zarr"
    url_hf = normalize_zarr_url("hf://buckets/scrollprize/datasets/test/a.zarr")
    assert url_hf == "https://huggingface.co/buckets/scrollprize/datasets/resolve/test/a.zarr"

    # Local OME-Zarr directory streaming (both with L1 and single-level L0 fallback)
    vol = np.arange(16 * 32 * 32, dtype=np.uint8).reshape(16, 32, 32)
    zdir_multi = _write_local_zarr_v2(tmp_path / "local_multi.zarr", vol, include_l1=True)
    with OMEZarrStreamer(zdir_multi) as st:
        sp0 = st.get_level_spec("0")
        sp1 = st.get_level_spec("1")
        assert sp0.shape == (16, 32, 32)
        assert sp1.shape == (8, 16, 16)
        sub, metrics = st.stream_subvolume(slice(2, 6), slice(4, 12), slice(4, 12), level="0")
        assert sub.shape == (4, 8, 8)
        assert np.array_equal(sub, vol[2:6, 4:12, 4:12])
        assert metrics.http_requests == 1


def test_vc3d_gap_detection_bridging_extension_and_meta_roundtrip(tmp_path: Path) -> None:
    vol, gt_zyxs, gt_curve_yx = _make_synthetic_curved_fold_volume_and_gt(mode="m7")
    # Inject a localized mid-Z crack right inside the severed fold gap
    vol[100:140, 120:155, 174:186] = 0
    zarr_dir = _write_local_zarr_v2(tmp_path / "fold_m7.zarr", vol, include_l1=False)  # tests L0->L1 fallback too!

    # Take interior window of GT and sever 2 columns (~40 L0 vx = ~375 um) right across the curved fold apex
    mid_c = gt_zyxs.shape[1] // 2
    severed_zyxs = gt_zyxs[:, 2:-2, :].copy()
    local_mid = mid_c - 2
    severed_zyxs[:, local_mid - 1 : local_mid + 1, :] = INVALID_SENTINEL

    in_seg_dir = tmp_path / "paths" / "seg_fold_gap"
    in_surf = TifxyzSurface(
        zyxs=severed_zyxs,
        scale_yx=(0.05, 0.05),
        uuid="seg_fold_gap_001",
        source="vc3d",
        voxel_size_um=9.362,
        grid_orientation={"z_direction_is_top_to_bottom": True},
        extra_meta={"custom_author": "community_segmenter"},
    )
    save_tifxyz(in_surf, in_seg_dir)
    (in_seg_dir / "corrections.json").write_text(json.dumps({"collections": []}), encoding="utf-8")

    # 1) Gap detection must locate the exact severed band
    gap_rep = detect_surface_gaps(load_tifxyz(in_seg_dir), voxel_size_um=9.362)
    assert len(gap_rep.internal_gaps) == 1
    gap = gap_rep.internal_gaps[0]
    assert gap.kind == "missing_band"
    assert gap.col_start == local_mid - 1 and gap.col_end == local_mid
    assert 40.0 <= gap.median_gap_vx <= 80.0

    # 2) Run 1-command VC3D CLI: bridge internal gap + auto-extend both sides + export proof PNG & report JSON
    out_seg_dir = tmp_path / "paths" / "seg_fold_gap_bridged"
    proof_png = tmp_path / "vc3d_proof.png"
    report_json = tmp_path / "vc3d_report.json"

    rc = vc3d_cli_main(
        [
            "--segment",
            str(in_seg_dir),
            "--volume",
            str(zarr_dir),
            "--out",
            str(out_seg_dir),
            "--mode",
            "m7",
            "--action",
            "auto",
            "--extend-left-cm",
            "0.04",
            "--extend-right-cm",
            "0.04",
            "--row-stride",
            "1",
            "--crop-pad-l1",
            "48",
            "--proof-png",
            str(proof_png),
            "--report-json",
            str(report_json),
        ]
    )
    assert rc == 0
    assert proof_png.is_file() and proof_png.stat().st_size > 200
    assert report_json.is_file()

    # 3) Verify VC3D folder contents, meta.json round-trip, preserved corrections.json, and isotropic geometry
    for fname in ("x.tif", "y.tif", "z.tif", "meta.json", "corrections.json"):
        assert (out_seg_dir / fname).is_file(), f"Missing VC3D file {fname}"

    meta = json.loads((out_seg_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["type"] == "seg"
    assert meta["format"] == "tifxyz"
    assert meta["scale"] == [0.05, 0.05]
    assert meta["parent_uuid"] == "seg_fold_gap_001"
    assert meta["custom_author"] == "community_segmenter"
    assert meta["grid_orientation"] == {"z_direction_is_top_to_bottom": True}
    assert meta["foldbridge3d_version"] == "3.1.0"

    reloaded = load_tifxyz(out_seg_dir)
    val = validate_tifxyz_geometry(reloaded, surface_dir=out_seg_dir)
    assert val.passed, f"Validation failed: {val.issues}"
    assert val.self_intersection_count == 0
    assert val.nonlocal_collision_count == 0
    assert val.noncanonical_invalid_count == 0
    assert 0.90 <= val.row_spacing_ratio <= 1.10
    assert 0.90 <= val.col_spacing_ratio <= 1.10
    assert val.anisotropy_ratio <= 1.15
    assert reloaded.shape_hw[1] > in_surf.shape_hw[1]  # extended beyond original width!

    # 4) Verify bridged vertices actually recovered the true curved fold (sub-2.5 L0 vx accuracy)
    vm_out = reloaded.valid_vertex_mask
    pts_yx = reloaded.zyxs[vm_out, 1:]
    errs = [float(np.min(np.hypot(gt_curve_yx[:, 0] - py, gt_curve_yx[:, 1] - px))) for py, px in pts_yx]
    assert float(np.median(errs)) < 2.5
    assert float(np.percentile(errs, 90.0)) < 4.5

    # 5) --validate-only CLI must return exit code 0 on the repaired VC3D segment
    assert vc3d_cli_main(["--segment", str(out_seg_dir), "--validate-only"]) == 0


def test_validator_rejects_self_intersections_and_bad_spacing(tmp_path: Path) -> None:
    # Build a figure-8 self-intersecting surface
    h, w = 6, 8
    zyxs = np.zeros((h, w, 3), dtype=np.float32)
    loop_x = np.array([100, 120, 140, 150, 130, 110, 130, 155], dtype=np.float32)
    loop_y = np.array([100, 100, 100, 120, 125, 115, 85, 85], dtype=np.float32)
    for r in range(h):
        zyxs[r, :, 0] = 50.0 + r * 20.0
        zyxs[r, :, 1] = loop_y
        zyxs[r, :, 2] = loop_x
    bad_dir = tmp_path / "self_intersecting.tifxyz"
    bad_surf = TifxyzSurface(zyxs=zyxs, scale_yx=(0.05, 0.05), uuid="bad_loop")
    save_tifxyz(bad_surf, bad_dir)

    rep = validate_tifxyz_geometry(load_tifxyz(bad_dir), surface_dir=bad_dir)
    assert not rep.passed
    assert rep.self_intersection_count > 0
    assert vc3d_cli_main(["--segment", str(bad_dir), "--validate-only"]) == 2

    # Build an undersampled anisotropic surface (step=40 vx while meta claims scale=0.05 -> 20 vx)
    aniso = np.zeros((6, 6, 3), dtype=np.float32)
    for r in range(6):
        for c in range(6):
            aniso[r, c] = (50.0 + r * 20.0, 100.0, 100.0 + c * 40.0)
    aniso_surf = TifxyzSurface(zyxs=aniso, scale_yx=(0.05, 0.05), uuid="aniso_bad")
    rep_a = validate_tifxyz_geometry(aniso_surf)
    assert not rep_a.passed
    assert rep_a.col_spacing_ratio > 1.8
    assert rep_a.anisotropy_ratio > 1.8


def test_tilt_invariant_displacement_smoothing_preserves_tilted_boundary_slices() -> None:
    """Regression test for v3.1: strongly tilted sheets must not suffer boundary-slice Z-drift."""
    tilt = 0.30
    z_size_l0 = 240
    z_mid = z_size_l0 * 0.5
    vol, gt_zyxs, gt_curve_yx = _make_synthetic_curved_fold_volume_and_gt(
        z_size_l0=z_size_l0, mode="m7", tilt_y_per_z=tilt
    )
    # Build L1 slices directly from L0 volume
    z_l0 = gt_zyxs[:, 0, 0]
    mid_c = gt_zyxs.shape[1] // 2
    anc_l0_yx = gt_zyxs[:, mid_c, 1:]
    anc_tan = gt_zyxs[:, mid_c + 1, 1:] - gt_zyxs[:, mid_c - 1, 1:]
    slices_l1 = [
        0.25
        * (
            vol[int(round(zv)), 0::2, 0::2].astype(np.float32)
            + vol[int(round(zv)), 0::2, 1::2].astype(np.float32)
            + vol[int(round(zv)), 1::2, 0::2].astype(np.float32)
            + vol[int(round(zv)), 1::2, 1::2].astype(np.float32)
        )
        for zv in z_l0
    ]
    res = run_foldbridge_on_slices(
        z_l0,
        slices_l1,
        (0, 0),
        anc_l0_yx,
        anc_tan,
        cfg=FoldBridgeConfig.for_surface_m7(max_steps_left=18, max_steps_right=18, step_ds_l1=3.0),
    )
    zyx_pred = res["zyxs_l0"]
    ok = res["valid_mask"]
    assert float(ok.mean()) > 0.95

    # Check TOP and BOTTOM boundary slices specifically against their tilted continuous GT curves!
    for boundary_row in (0, len(z_l0) - 1):
        zv = float(z_l0[boundary_row])
        shifted_gt_y = gt_curve_yx[:, 0] + (zv - z_mid) * tilt
        shifted_gt_x = gt_curve_yx[:, 1]
        pred_row_yx = zyx_pred[boundary_row, ok[boundary_row], 1:]
        errs = [
            float(np.min(np.hypot(shifted_gt_y - py, shifted_gt_x - px)))
            for py, px in pred_row_yx
        ]
        assert float(np.median(errs)) < 2.5, f"Boundary row {boundary_row} drifted: med={np.median(errs):.2f} L0 vx"


def test_vc3d_step_tear_detection_and_ct_mode_bridging(tmp_path: Path) -> None:
    """Detect a stitched geometric step tear (> 2.5x spacing) and bridge it in pure raw CT mode."""
    vol, gt_zyxs, gt_curve_yx = _make_synthetic_curved_fold_volume_and_gt(mode="ct")
    zarr_dir = _write_local_zarr_v2(tmp_path / "fold_ct.zarr", vol, include_l1=True)

    # Create a step tear by removing 3 interior columns around the fold apex without inserting sentinels
    mid_c = gt_zyxs.shape[1] // 2
    torn_zyxs = np.concatenate([gt_zyxs[:, 1 : mid_c - 1, :], gt_zyxs[:, mid_c + 2 : -1, :]], axis=1)
    torn_dir = tmp_path / "paths" / "seg_step_tear"
    save_tifxyz(
        TifxyzSurface(zyxs=torn_zyxs, scale_yx=(0.05, 0.05), uuid="seg_step_tear", voxel_size_um=9.362),
        torn_dir,
    )

    gap_rep = detect_surface_gaps(load_tifxyz(torn_dir), voxel_size_um=9.362)
    assert len(gap_rep.internal_gaps) == 1
    assert gap_rep.internal_gaps[0].kind == "step_tear"
    assert gap_rep.internal_gaps[0].median_gap_vx >= 55.0

    out_dir = tmp_path / "paths" / "seg_step_tear_fixed"
    report = bridge_and_extend_vc3d_segment(
        torn_dir,
        zarr_dir,
        out_dir,
        mode="ct",
        action="bridge",
        row_stride=1,
        crop_pad_l1=48,
    )
    assert len(report["bridged_gaps"]) == 1
    assert report["bridged_gaps"][0]["bridged"] is True
    assert report["validation"]["passed"] is True
    assert report["validation"]["self_intersection_count"] == 0

    repaired = load_tifxyz(out_dir)
    assert repaired.shape_hw[1] > torn_zyxs.shape[1]  # inserted bridged columns!
    pts_yx = repaired.zyxs[repaired.valid_vertex_mask, 1:]
    errs = [float(np.min(np.hypot(gt_curve_yx[:, 0] - py, gt_curve_yx[:, 1] - px))) for py, px in pts_yx]
    assert float(np.median(errs)) < 2.5


def test_validator_catches_noncanonical_invalids_and_bad_meta_json(tmp_path: Path) -> None:
    """Ensure validator catches non-canonical NaN invalid vertices and malformed VC3D meta.json."""
    zyxs = np.zeros((6, 6, 3), dtype=np.float32)
    for r in range(6):
        for c in range(6):
            zyxs[r, c] = (50.0 + r * 20.0, 100.0, 100.0 + c * 20.0)
    zyxs[0, 0] = (np.nan, np.nan, np.nan)
    surf_nan = TifxyzSurface(zyxs=zyxs, scale_yx=(0.05, 0.05), uuid="nan_test")
    rep_nan = validate_tifxyz_geometry(surf_nan)
    assert not rep_nan.passed
    assert rep_nan.noncanonical_invalid_count == 1

    # Valid surface saved cleanly, then remove required VC3D key from meta.json
    clean_dir = tmp_path / "broken_meta.tifxyz"
    surf_nan.canonicalize_invalid_inplace()
    save_tifxyz(surf_nan, clean_dir)
    meta_p = clean_dir / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    del meta["bbox"]
    meta_p.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    rep_meta = validate_tifxyz_geometry(load_tifxyz(clean_dir), surface_dir=clean_dir)
    assert not rep_meta.passed
    assert any("bbox" in msg for msg in rep_meta.issues)


def test_export_foldbridge_to_tifxyz_isotropic_spacing_and_meta_preservation(tmp_path: Path) -> None:
    """Exported curved tilted sheet must maintain exact isotropic ~20 vx spacing and preserve metadata."""
    from foldbridge3d import export_foldbridge_to_tifxyz

    m, w = 25, 41
    s = np.linspace(0.0, 240.0, w, dtype=np.float32)
    x = 200.0 + 180.0 * np.sin(s / 180.0)
    y = 200.0 + 180.0 * (1.0 - np.cos(s / 180.0))
    zyxs = np.zeros((m, w, 3), dtype=np.float32)
    for i in range(m):
        zyxs[i, :, 0] = 500.0 + i * 10.0
        zyxs[i, :, 1] = y + i * 2.0
        zyxs[i, :, 2] = x

    out_dir = tmp_path / "iso_curved.tifxyz"
    surf = export_foldbridge_to_tifxyz(
        zyxs,
        out_dir,
        step_z_l0=10.0,
        step_s_l0=6.0,
        voxel_size_um=9.362,
        uuid="iso_curved_v31",
        grid_orientation={"z_direction_is_top_to_bottom": True},
        extra_meta={"scroll": "PHercParis4"},
    )
    rep = validate_tifxyz_geometry(surf, surface_dir=out_dir)
    assert rep.passed, f"Unexpected issues: {rep.issues}"
    assert 19.0 <= rep.median_row_step_vx <= 21.0
    assert 19.0 <= rep.median_col_step_vx <= 21.0
    assert rep.anisotropy_ratio <= 1.06
    assert rep.self_intersection_count == 0
    reloaded = load_tifxyz(out_dir)
    assert reloaded.grid_orientation == {"z_direction_is_top_to_bottom": True}
    assert reloaded.extra_meta["scroll"] == "PHercParis4"


