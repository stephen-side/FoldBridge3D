# SPDX-License-Identifier: MIT
"""Standalone unit tests for `foldbridge3d` release package."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from foldbridge3d import (
    FoldBridgeConfig,
    export_foldbridge_to_tifxyz,
    extract_centerline_anchor_from_tifxyz,
    load_tifxyz,
    run_foldbridge_on_slices,
)
from foldbridge3d.cli import build_arg_parser


def test_foldbridge3d_ct_mode_crosses_hairpin_fold_and_bridges_crack() -> None:
    m_slices, h, w = 11, 220, 260
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    s_dense = np.linspace(-95.0, 95.0, 1200, dtype=np.float32)
    x_true = 130.0 + s_dense * 0.85
    y_true = 110.0 + 38.0 * np.tanh(s_dense / 32.0)

    tx, ty = np.gradient(x_true), np.gradient(y_true)
    tn = np.maximum(np.hypot(tx, ty), 1e-6)
    nx, ny = ty / tn, -tx / tn

    dist_min = np.full((h, w), 1e6, dtype=np.float32)
    sdist = np.zeros((h, w), dtype=np.float32)
    for k in range(0, s_dense.size, 3):
        d2 = (yy - y_true[k]) ** 2 + (xx - x_true[k]) ** 2
        better = d2 < dist_min
        dist_min[better] = d2[better]
        sdist[better] = (yy[better] - y_true[k]) * ny[k] + (xx[better] - x_true[k]) * nx[k]

    img = (
        95.0
        - 60.0 * np.exp(-0.5 * ((sdist + 2.2) / 1.1) ** 2)
        + 65.0 * np.exp(-0.5 * ((sdist - 1.0) / 1.2) ** 2)
        + 60.0 * np.exp(-0.5 * ((sdist + 8.5) / 1.3) ** 2)
    ).astype(np.float32)

    slices = []
    for i in range(m_slices):
        sl = img.copy()
        if i == m_slices // 2:
            sl[:, 148:168] = 85.0
        slices.append(sl)

    z_l0 = np.linspace(7000.0, 9000.0, m_slices, dtype=np.float32)
    mid_k = s_dense.size // 2
    anc_l0_yx = np.tile(np.array([[y_true[mid_k] * 2.0 + 0.5, x_true[mid_k] * 2.0 + 0.5]], dtype=np.float32), (m_slices, 1))
    anc_tan = np.tile(np.array([[ty[mid_k] / tn[mid_k], tx[mid_k] / tn[mid_k]]], dtype=np.float32), (m_slices, 1))

    res = run_foldbridge_on_slices(
        z_l0, slices, (0, 0), anc_l0_yx, anc_tan, cfg=FoldBridgeConfig(step_ds_l1=5.0, max_steps_left=16, max_steps_right=16)
    )
    pts_l1, ok = res["local_l1_yx"], res["valid_mask"]
    assert float(np.mean(ok)) > 0.90
    errs = [float(np.min(np.hypot(y_true - pts_l1[i, j, 0], x_true - pts_l1[i, j, 1]))) for i in range(m_slices) for j in range(pts_l1.shape[1]) if ok[i, j]]
    assert float(np.median(errs)) < 1.5
    assert float(np.max(errs)) < 3.5


def test_foldbridge3d_surface_m7_bridges_holes_and_roundtrips_tifxyz(tmp_path: Path) -> None:
    m_slices, h, w = 9, 160, 220
    yy, xx = np.meshgrid(np.arange(h, dtype=np.float32), np.arange(w, dtype=np.float32), indexing="ij")
    s_dense = np.linspace(-80.0, 80.0, 800, dtype=np.float32)
    x_true = 110.0 + s_dense * 0.90
    y_true = 80.0 + 28.0 * np.tanh(s_dense / 28.0)

    tx, ty = np.gradient(x_true), np.gradient(y_true)
    tn = np.maximum(np.hypot(tx, ty), 1e-6)
    nx, ny = ty / tn, -tx / tn

    dist_min = np.full((h, w), 1e6, dtype=np.float32)
    sdist = np.zeros((h, w), dtype=np.float32)
    for k in range(0, s_dense.size, 3):
        d2 = (yy - y_true[k]) ** 2 + (xx - x_true[k]) ** 2
        better = d2 < dist_min
        dist_min[better] = d2[better]
        sdist[better] = (yy[better] - y_true[k]) * ny[k] + (xx[better] - x_true[k]) * nx[k]

    m7_img = (255.0 * np.exp(-0.5 * (sdist / 1.1) ** 2) + 255.0 * np.exp(-0.5 * ((sdist + 9.0) / 1.1) ** 2)).clip(0, 255).astype(np.float32)
    slices = []
    for i in range(m_slices):
        sl = m7_img.copy()
        if i in (3, 4):
            sl[:, 132:137] = 0.0
        slices.append(sl)

    z_l0 = np.linspace(5000.0, 5480.0, m_slices, dtype=np.float32)
    mid_k = s_dense.size // 2
    anc_l0_yx = np.tile(np.array([[y_true[mid_k] * 2.0 + 0.5, x_true[mid_k] * 2.0 + 0.5]], dtype=np.float32), (m_slices, 1))
    anc_tan = np.tile(np.array([[ty[mid_k] / tn[mid_k], tx[mid_k] / tn[mid_k]]], dtype=np.float32), (m_slices, 1))

    res = run_foldbridge_on_slices(
        z_l0, slices, (0, 0), anc_l0_yx, anc_tan, cfg=FoldBridgeConfig.for_surface_m7(max_steps_left=20, max_steps_right=20, step_ds_l1=3.0)
    )
    assert float(res["valid_mask"].mean()) >= 0.95

    out_dir = tmp_path / "out.tifxyz"
    export_foldbridge_to_tifxyz(res["zyxs_l0"], out_dir, step_z_l0=60.0, step_s_l0=res["step_l0_vx"])
    reloaded = load_tifxyz(out_dir)
    z2, anc2, tan2, _ = extract_centerline_anchor_from_tifxyz(reloaded, row_stride=2)
    assert len(z2) >= 3 and anc2.shape[1] == 2 and tan2.shape[1] == 2

    ns = build_arg_parser().parse_args(["--seed", str(out_dir), "--volume", "s3://example/m7.zarr", "--out", str(tmp_path / "w.tifxyz")])
    assert ns.mode == "m7"
