# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Production CLI for `FoldBridge3D v3.0`: Extend any `.tifxyz` seed surface across high-curvature crush folds.

Works out-of-the-box with official Vesuvius Challenge `surface-m7` OME-Zarr volumes (`--mode m7`, recommended,
`~2.4 L0 vx` median accuracy in `~13s` CPU) or raw CT OME-Zarr volumes (`--mode ct`, zero neural models required).

Example:
    python -m foldbridge3d.cli \\
        --seed seed_patch.tifxyz \\
        --volume s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \\
        --mode m7 \\
        --voxel-um 9.362 \\
        --extend-left-cm 1.7 \\
        --extend-right-cm 1.7 \\
        --out extended_wide.tifxyz \\
        --proof-png fold_proof.png
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
import httpx
import numpy as np

from .core import (
    FoldBridgeConfig,
    export_foldbridge_to_tifxyz,
    extract_centerline_anchor_from_tifxyz,
    render_fold_crossing_proof_png,
    run_foldbridge_on_slices,
)
from .s3_zarr_streamer import OMEZarrStreamer
from .tifxyz_io import load_tifxyz


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="foldbridge3d",
        description="FoldBridge3D v3.0: Curvature-adaptive dipole-locked Viterbi fold-crossing unwrapper (.tifxyz).",
    )
    ap.add_argument("--seed", type=Path, required=True, help="Input .tifxyz seed surface directory.")
    ap.add_argument("--volume", type=str, required=True, help="OME-Zarr URI or local path (surface-m7 or raw CT).")
    ap.add_argument("--out", type=Path, required=True, help="Output extended .tifxyz directory.")
    ap.add_argument("--mode", choices=("m7", "ct"), default="m7", help="Tracking mode: 'm7' (surface-m7) or 'ct' (raw CT).")
    ap.add_argument("--voxel-um", type=float, default=9.362, help="Level-0 voxel size in microns (default: 9.362).")
    ap.add_argument("--extend-left-cm", type=float, default=1.7, help="Arc-length to extend left (-s) in cm.")
    ap.add_argument("--extend-right-cm", type=float, default=1.7, help="Arc-length to extend right (+s) in cm.")
    ap.add_argument("--step-ds-l1", type=float, default=3.0, help="Arc-length marching step in L1 voxels (default: 3.0 = 6 L0 vx).")
    ap.add_argument("--row-stride", type=int, default=3, help="Row stride along seed Z axis (default: 3 = 60 L0 vx).")
    ap.add_argument("--col-idx", type=int, default=None, help="Optional seed column index (auto-selected if omitted).")
    ap.add_argument("--crop-pad-l1", type=int, default=320, help="L1 XY crop padding around seed spine.")
    ap.add_argument("--proof-png", type=Path, default=None, help="Optional 2x3 multi-Z fold-crossing CT proof PNG.")
    ap.add_argument("--uuid", type=str, default=None, help="Optional UUID metadata for output .tifxyz.")
    return ap


def main(argv: list[str] | None = None) -> int:
    t0 = time.monotonic()
    args = build_arg_parser().parse_args(argv)

    surf = load_tifxyz(args.seed)
    z_l0, anc_yx, anc_tan, _ = extract_centerline_anchor_from_tifxyz(
        surf, row_stride=args.row_stride, col_idx=args.col_idx
    )
    step_l0 = float(args.step_ds_l1) * 2.0
    n_left = max(1, int(round((float(args.extend_left_cm) * 10000.0 / float(args.voxel_um)) / step_l0)))
    n_right = max(1, int(round((float(args.extend_right_cm) * 10000.0 / float(args.voxel_um)) / step_l0)))

    cfg = (
        FoldBridgeConfig.for_surface_m7(max_steps_left=n_left, max_steps_right=n_right, step_ds_l1=args.step_ds_l1)
        if args.mode == "m7"
        else FoldBridgeConfig(max_steps_left=n_left, max_steps_right=n_right, step_ds_l1=args.step_ds_l1)
    )

    y_l1_anc = (anc_yx[:, 0] - 0.5) * 0.5
    x_l1_anc = (anc_yx[:, 1] - 0.5) * 0.5
    pad = max(int(args.crop_pad_l1), int(round(max(n_left, n_right) * float(args.step_ds_l1) * 0.85)) + 96)

    with httpx.Client(timeout=45.0, follow_redirects=True, limits=httpx.Limits(max_connections=32)) as client:
        with OMEZarrStreamer(args.volume, max_subvolume_bytes=128 * 1024 * 1024, max_cache_bytes=1024**3, client=client) as st:
            sp1 = st.get_level_spec("1")
            vz, vy, vx = sp1.shape
            oy_l1 = max(0, int(np.floor(y_l1_anc.min())) - pad)
            ey_l1 = min(vy, int(np.ceil(y_l1_anc.max())) + pad)
            ox_l1 = max(0, int(np.floor(x_l1_anc.min())) - pad)
            ex_l1 = min(vx, int(np.ceil(x_l1_anc.max())) + pad)

            print(
                f"[foldbridge3d] Streaming {len(z_l0)} L1 slices ({ey_l1-oy_l1}x{ex_l1-ox_l1}) mode={args.mode} "
                f"steps=(-{n_left}, +{n_right})...",
                flush=True,
            )
            slices_l1 = []
            for zv in z_l0:
                zl1 = max(0, min(vz - 1, int(round((zv - 0.5) * 0.5))))
                sub, _ = st.stream_subvolume(slice(zl1, zl1 + 1), slice(oy_l1, ey_l1), slice(ox_l1, ex_l1), level="1")
                slices_l1.append(sub[0].astype(np.float32))

    t_alg0 = time.monotonic()
    res = run_foldbridge_on_slices(z_l0, slices_l1, (oy_l1, ox_l1), anc_yx, anc_tan, cfg=cfg)
    t_alg = time.monotonic() - t_alg0

    step_z = float(np.median(np.abs(np.diff(z_l0)))) if len(z_l0) > 1 else 60.0
    out_surf = export_foldbridge_to_tifxyz(
        res["zyxs_l0"],
        args.out,
        step_z_l0=step_z,
        step_s_l0=res["step_l0_vx"],
        voxel_size_um=args.voxel_um,
        uuid=args.uuid or args.out.stem,
    )
    if args.proof_png is not None:
        render_fold_crossing_proof_png(
            slices_l1, z_l0, res["local_l1_yx"], res["valid_mask"], res["anchor_col_idx"], args.proof_png
        )

    summary = {
        "out_dir": str(args.out),
        "mode": args.mode,
        "out_shape_hw": list(out_surf.shape_hw),
        "valid_vertex_frac": round(float(out_surf.valid_vertex_mask.mean()), 4),
        "median_arc_width_cm": round(res["median_arc_width_l0_vx"] * float(args.voxel_um) / 10000.0, 3),
        "mean_dipole_corr": res["mean_dipole_corr"],
        "cpu_algorithm_s": round(t_alg, 2),
        "total_elapsed_s": round(time.monotonic() - t0, 2),
    }
    print("[foldbridge3d] COMPLETE:", json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
