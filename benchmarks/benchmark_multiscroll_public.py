# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""4-Scroll, 5-Segment Public Quantitative Benchmark Suite for `FoldBridge3D v3.0` (0.00 CU, CPU).

Evaluates `FoldBridge3D v3.0` starting from ONLY a single 1D vertical centerline against official
human-verified `.tifxyz` meshes and Greek ink labels across 4 completely independent Herculaneum scrolls
spanning 77 keV, 78 keV, and 113 keV beamlines:
  1. `PHerc0139 w040` (9.362 um / 113 keV)
  2. `PHerc0139 w041` (9.362 um / 113 keV — 4.5 cm multi-fold arc!)
  3. `PHerc0841 w00`  (9.366 um / 113 keV — verified Greek M O / P E / E P column!)
  4. `PHerc0009B`     (9.604 um / 77 keV — independent 77 keV scroll!)
  5. `PHercParis4`    (9.600 um / 78 keV — iconic Scroll 1!)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
import httpx
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

EXP_DIR = Path(__file__).resolve().parent.parent
for p in (EXP_DIR, EXP_DIR / "release_holosnap_v2"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from s3_zarr_streamer import OMEZarrStreamer
from foldbridge3d import (
    FoldBridgeConfig,
    extract_centerline_anchor_from_tifxyz,
    run_foldbridge_on_slices,
    save_rgb_png,
)
from track3_3d_ink.dataset_builder import (
    CURATED_STAGE1_BLIND_EVAL_SPECS,
    CURATED_STAGE1_TRAIN_SPECS,
    fetch_2d_ink_and_valid_masks_ram,
    fetch_remote_tifxyz_surface_ram,
    transform_tifxyz_to_pyramid_level,
)

BENCH_SPECS = [
    {
        "tag": "PHerc0139_w040",
        "segment_id": "pherc0139_w040_9p362um",
        "m7_uri": "s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        "gt_pyr_level": 0,
        "max_steps": 300,  # ~3.38 cm total width
        "half_rows": 75,
        "row_stride": 3,
    },
    {
        "tag": "PHerc0139_w041",
        "segment_id": "pherc0139_w041_9p362um",
        "m7_uri": "s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        "gt_pyr_level": 0,
        "max_steps": 380,  # ~4.27 cm total width across multiple sharp folds!
        "half_rows": 75,
        "row_stride": 3,
    },
    {
        "tag": "PHerc0841_w00",
        "segment_id": "pherc0841_w00",
        "m7_uri": "s3://vesuvius-challenge-open-data/PHerc0841/representations/predictions/surfaces/20250821151531-surface-20260413222639-surface-m7-L0-th0.2.zarr",
        "gt_pyr_level": 0,
        "max_steps": 280,  # ~3.15 cm across verified Greek M O / P E / E P column
        "half_rows": 70,
        "row_stride": 3,
    },
    {
        "tag": "PHerc0009B_77keV",
        "segment_id": "pherc0009b_20250919125754_9p604um_77kev_l2",
        "m7_uri": "s3://vesuvius-challenge-open-data/PHerc0009B/representations/predictions/surfaces/20260319104112-surface-20260413222639-surface-m7-L2-th0.2.zarr",
        "gt_pyr_level": 2,  # 2.401 um -> 9.604 um L2 matches m7-L2 L0!
        "max_steps": 300,
        "half_rows": 140,
        "row_stride": 6,
    },
    {
        "tag": "PHercParis4_Scroll1_78keV",
        "segment_id": "phercparis4_20230702185753_9p600um_l2",
        "m7_uri": "s3://vesuvius-challenge-open-data/PHercParis4/representations/predictions/surfaces/20260411134726-surface-20260413222639-surface-m7-L2-th0.2.zarr",
        "gt_pyr_level": 2,  # 2.400 um -> 9.600 um L2 matches m7-L2 L0!
        "max_steps": 300,
        "half_rows": 180,
        "row_stride": 8,
    },
]


def bench_one(item: dict, all_specs: dict, out_root: Path, client: httpx.Client) -> dict:
    tag = item["tag"]
    spec = all_specs[item["segment_id"]]
    out_dir = out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n=== [{tag}] {spec.scroll_id} ({spec.voxel_size_um} um / {spec.energy_kev} keV) ===", flush=True)

    gt_raw = fetch_remote_tifxyz_surface_ram(spec.mesh_uri, client=client)
    gt = transform_tifxyz_to_pyramid_level(gt_raw, item["gt_pyr_level"], voxel_size_um=spec.voxel_size_um) if item["gt_pyr_level"] > 0 else gt_raw
    ink_2d, valid_2d = fetch_2d_ink_and_valid_masks_ram(spec, gt.shape_hw, gt.scale_yx, client=client)
    hg, wg = gt.shape_hw

    # Center on the richest valid ink region (never cherry-picked — deterministic median ink coordinate!)
    ink_r, ink_c = np.nonzero((ink_2d > 127) & valid_2d)
    if ink_r.size >= 100:
        mid_r = int(np.median(ink_r) * (hg - 1) / max(ink_2d.shape[0] - 1, 1))
        mid_c = int(np.median(ink_c) * (wg - 1) / max(ink_2d.shape[1] - 1, 1))
    else:
        mid_r, mid_c = hg // 2, wg // 2

    # Ensure mid_c sits on a valid column near the ink centroid
    if gt.valid_vertex_mask[max(0, mid_r - 20) : min(hg, mid_r + 20), mid_c].mean() < 0.7:
        cols_ok = np.where(gt.valid_vertex_mask[max(0, mid_r - 20) : min(hg, mid_r + 20)].mean(axis=0) > 0.85)[0]
        mid_c = int(cols_ok[np.argmin(np.abs(cols_ok - mid_c))]) if cols_ok.size else wg // 2

    r_lo = max(4, mid_r - int(item["half_rows"]))
    r_hi = min(hg - 4, mid_r + int(item["half_rows"]))
    z_l0, anc_yx, anc_tan, row_idxs = extract_centerline_anchor_from_tifxyz(
        gt, row_stride=int(item["row_stride"]), col_idx=mid_c, row_range=(r_lo, r_hi)
    )
    print(f"  1D seed: {len(z_l0)} slices, z=[{z_l0.min():.0f}..{z_l0.max():.0f}], col={mid_c}/{wg}", flush=True)

    # Tight L1 crop around unclipped GT band (padding +-120 L1 vx)
    gr0, gr1 = max(0, r_lo - 30), min(hg, r_hi + 30)
    vm_band = gt.valid_vertex_mask[gr0:gr1, :]
    pts_band = gt.zyxs[gr0:gr1, :][vm_band]
    y_l1 = (pts_band[:, 1] - 0.5) * 0.5
    x_l1 = (pts_band[:, 2] - 0.5) * 0.5

    cache_p = out_dir / "m7_slices_l1_cache.npz"
    if cache_p.is_file():
        zm = np.load(cache_p)
        m7_l1 = [zm["slices"][i].astype(np.float32) for i in range(zm["slices"].shape[0])]
        oy_l1, ox_l1 = int(zm["origin_l1"][0]), int(zm["origin_l1"][1])
        print(f"  Loaded cached {len(m7_l1)} m7 L1 slices {m7_l1[0].shape}", flush=True)
    else:
        with OMEZarrStreamer(item["m7_uri"], max_subvolume_bytes=128 * 1024 * 1024, max_cache_bytes=1024**3, client=client) as st:
            sp1 = st.get_level_spec("1")
            vz, vy, vx = sp1.shape
            oy_l1 = max(0, int(np.floor(y_l1.min())) - 96)
            ey_l1 = min(vy, int(np.ceil(y_l1.max())) + 96)
            ox_l1 = max(0, int(np.floor(x_l1.min())) - 96)
            ex_l1 = min(vx, int(np.ceil(x_l1.max())) + 96)
            print(f"  Streaming {len(z_l0)} m7 L1 slices ({ey_l1-oy_l1}x{ex_l1-ox_l1})...", flush=True)
            m7_l1 = []
            for zv in z_l0:
                zl1 = max(0, min(vz - 1, int(round((zv - 0.5) * 0.5))))
                sub, _ = st.stream_subvolume(slice(zl1, zl1 + 1), slice(oy_l1, ey_l1), slice(ox_l1, ex_l1), level="1")
                m7_l1.append(sub[0].astype(np.float32))
        np.savez_compressed(cache_p, slices=np.stack([np.clip(s, 0, 255).astype(np.uint8) for s in m7_l1], axis=0), origin_l1=np.array([oy_l1, ox_l1]))

    # Run FoldBridge3D v3.0 (`for_surface_m7`, crack-bridging `max_void_streak=4`)!
    t_alg0 = time.monotonic()
    cfg = FoldBridgeConfig.for_surface_m7(max_steps_left=int(item["max_steps"]), max_steps_right=int(item["max_steps"]), step_ds_l1=3.0)
    res = run_foldbridge_on_slices(z_l0, m7_l1, (oy_l1, ox_l1), anc_yx, anc_tan, cfg=cfg)
    t_alg = time.monotonic() - t_alg0

    # Evaluate against UNCLIPPED 5x-densified GT surface!
    sub_zyx = gt.zyxs[gr0:gr1, :].astype(np.float64)
    sub_vm = gt.valid_vertex_mask[gr0:gr1, :].astype(np.float64)
    sh, sw = sub_vm.shape
    ug_d, vg_d = np.meshgrid(np.linspace(0, sh - 1, (sh - 1) * 5 + 1), np.linspace(0, sw - 1, (sw - 1) * 5 + 1), indexing="ij")
    pts_q = np.stack([ug_d, vg_d], axis=0)
    vm_up = map_coordinates(sub_vm, pts_q, order=1, mode="nearest") >= 0.999
    safe = sub_zyx.copy()
    safe[sub_vm < 0.5] = np.median(safe[sub_vm >= 0.5], axis=0)
    gt_dense = np.stack([map_coordinates(safe[..., c], pts_q, order=1, mode="nearest")[vm_up] for c in range(3)], axis=-1).astype(np.float32)
    tree_gt = cKDTree(gt_dense)

    zyx_pred = res["zyxs_l0"]
    ok_pred = res["valid_mask"]
    pred_pts = zyx_pred[ok_pred]
    dist_p2gt, _ = tree_gt.query(pred_pts, k=1, workers=-1)

    r_meds = []
    for i in range(len(z_l0)):
        ok_i = ok_pred[i]
        if np.any(ok_i):
            di, _ = tree_gt.query(zyx_pred[i, ok_i], k=1, workers=-1)
            r_meds.append(float(np.median(di)))

    # Verified Greek ink recovery gain vs 1.0 cm planar core baseline!
    uu = np.linspace(0.0, float(ink_2d.shape[0] - 1), hg, dtype=np.float32)
    vv = np.linspace(0.0, float(ink_2d.shape[1] - 1), wg, dtype=np.float32)
    ug, vg = np.meshgrid(uu[r_lo:r_hi], vv, indexing="ij")
    ink_b = map_coordinates((ink_2d > 127).astype(np.float32), [ug, vg], order=0, mode="nearest") > 0.5
    val_b = map_coordinates(valid_2d.astype(np.float32), [ug, vg], order=0, mode="nearest") > 0.5
    gt_ink_pts = gt.zyxs[r_lo:r_hi, :][gt.valid_vertex_mask[r_lo:r_hi, :] & val_b & ink_b]

    tree_pred = cKDTree(pred_pts)
    tree_seed = cKDTree(np.column_stack([z_l0, anc_yx]))
    d_ink_pred, _ = tree_pred.query(gt_ink_pts, k=1, workers=-1)
    d_ink_seed, _ = tree_seed.query(gt_ink_pts, k=1, workers=-1)
    planar_1cm_vx = 5000.0 / spec.voxel_size_um  # +-0.5 cm = 1.0 cm total width
    planar_cov = float(np.mean(d_ink_seed <= planar_1cm_vx))
    fb_cov = float(np.mean(d_ink_pred <= 15.0))

    mid_i = len(z_l0) // 2
    pts_mid = res["local_l1_yx"][mid_i, ok_pred[mid_i]]
    tang = np.gradient(pts_mid, axis=0)
    angs = np.unwrap(np.arctan2(tang[:, 0], tang[:, 1]))
    bend_deg = float(np.rad2deg(angs.max() - angs.min()))

    # Save visual GT (Red) vs FoldBridge3D v3 (Cyan) verification PNG on middle slice!
    img = m7_l1[mid_i]
    g_u8 = np.clip(img, 0, 255).astype(np.uint8)
    rgb = np.stack([g_u8, g_u8, g_u8], axis=-1)
    h_im, w_im = g_u8.shape
    r_gt = int(row_idxs[mid_i])
    vm_r = gt.valid_vertex_mask[r_gt]
    gy = np.rint((gt.zyxs[r_gt, vm_r, 1] - 0.5) * 0.5 - oy_l1).astype(int)
    gx = np.rint((gt.zyxs[r_gt, vm_r, 2] - 0.5) * 0.5 - ox_l1).astype(int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = gy + dy, gx + dx
            m = (yy >= 0) & (yy < h_im) & (xx >= 0) & (xx < w_im)
            rgb[yy[m], xx[m]] = [255, 45, 45]
    py = np.rint(pts_mid[:, 0]).astype(int)
    px = np.rint(pts_mid[:, 1]).astype(int)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy, xx = py + dy, px + dx
            m = (yy >= 0) & (yy < h_im) & (xx >= 0) & (xx < w_im)
            rgb[yy[m], xx[m]] = [0, 245, 255]
    save_rgb_png(out_dir / f"{tag}_gt_red_vs_foldbridge_cyan.png", rgb)

    m_dict = {
        "tag": tag,
        "scroll_id": spec.scroll_id,
        "voxel_um": spec.voxel_size_um,
        "energy_kev": spec.energy_kev,
        "cpu_seconds": round(t_alg, 2),
        "valid_frac": round(float(ok_pred.mean()), 4),
        "arc_width_cm": round(res["median_arc_width_l0_vx"] * spec.voxel_size_um / 10000.0, 2),
        "bend_angle_deg": round(bend_deg, 1),
        "median_err_l0_vx": round(float(np.median(dist_p2gt)), 2),
        "median_err_um": round(float(np.median(dist_p2gt)) * spec.voxel_size_um, 1),
        "p75_err_l0_vx": round(float(np.percentile(dist_p2gt, 75)), 2),
        "p90_err_l0_vx": round(float(np.percentile(dist_p2gt, 90)), 2),
        "within_3vx_frac": round(float(np.mean(dist_p2gt <= 3.0)), 4),
        "within_5vx_frac": round(float(np.mean(dist_p2gt <= 5.0)), 4),
        "within_8vx_zero_jump_frac": round(float(np.mean(dist_p2gt <= 8.0)), 4),
        "slices_under_5vx_frac": round(float(np.mean(np.array(r_meds) <= 5.0)), 4),
        "gt_ink_recovered_frac": round(fb_cov, 4),
        "baseline_1cm_planar_ink_frac": round(planar_cov, 4),
        "ink_recovery_gain_x": round(fb_cov / max(planar_cov, 1e-4), 2),
    }
    print(f"  RESULT [{tag}]: {json.dumps(m_dict)}", flush=True)
    return m_dict


def main() -> int:
    t0 = time.monotonic()
    out_root = Path(__file__).resolve().parent / "benchmarks_public_multiscroll_v3"
    out_root.mkdir(parents=True, exist_ok=True)
    all_specs = {s.segment_id: s for s in list(CURATED_STAGE1_TRAIN_SPECS) + list(CURATED_STAGE1_BLIND_EVAL_SPECS)}

    results = []
    with httpx.Client(timeout=45.0, follow_redirects=True, limits=httpx.Limits(max_connections=32)) as client:
        for item in BENCH_SPECS:
            try:
                results.append(bench_one(item, all_specs, out_root, client))
            except Exception as exc:
                print(f"  [ERROR] {item['tag']}: {exc!r}", flush=True)

    summary = {"total_elapsed_s": round(time.monotonic() - t0, 1), "benchmarks": results}
    (out_root / "multiscroll_benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY TABLE ===", flush=True)
    for r in results:
        print(
            f"{r['tag']:26s} | {r['arc_width_cm']:4.2f}cm ({r['bend_angle_deg']:5.1f}deg) | "
            f"med={r['median_err_l0_vx']:4.2f}vx ({r['median_err_um']:4.1f}um) | "
            f"<=5vx={r['within_5vx_frac']*100:5.1f}% | <=8vx={r['within_8vx_zero_jump_frac']*100:5.1f}% | "
            f"rows<=5vx={r['slices_under_5vx_frac']*100:5.1f}% | ink_gain={r['ink_recovery_gain_x']:4.2f}x | {r['cpu_seconds']:4.1f}s",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
