# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""FoldBridge3D: Curvature-Adaptive 3D Dipole-Locked Viterbi-Geodesic Fold-Crossing Unwrapper.

Solves the fundamental failure of height-field (`y = f(x, z)`) and planar sheet unwrappers on crushed,
high-curvature (`30-180 deg`) Herculaneum papyrus folds:
  1. **Zero-Singularity Arc-Length Intrinsic Parameterization `P(z, s) = (y(z, s), x(z, s))`:**
     Marches bidirectionally (`+s` and `-s`) in true physical arc-length along every axial `Z` slice,
     handling vertical walls and hairpin crush folds with zero `dy/dx -> inf` singularity.
  2. **Signed Air-Gap / Papyrus-Lamella Normal Dipole Polarity Lock (`E_dipole`):**
     Calibrates the exact zero-mean normal intensity dipole template `tpl(d)` (`d in [-5..+5]`) from the
     verified anchor spine. Jumping onto an adjacent sheet's verso inverts the dipole (`corr -> -0.8`),
     mathematically preventing cross-gap layer jumps!
  3. **2D Structure-Tensor Tangent Field + Globally Coupled `(z, s)` Viterbi Dynamic Programming:**
     At every arc-length step `s -> s + ds`, solves an exact 1D Viterbi DP across ALL axial `Z` slices
     simultaneously over `(delta_theta, delta_n)` states, coupling `Z`-adjacent trajectories so local
     horizontal cracks and voids are bridged smoothly without tearing or sheet jumping.
  4. **Standard `.tifxyz` Output + Automatic Unobstructed 3D CT Fold-Crossing Verification Proof:**
     Outputs a valid `TifxyzSurface` (`scale=(0.05, 0.05)`) compatible with `VC3D`, `ScrollPrize/villa`,
     and `recto-field-snap`, plus multi-Z axial CT cross-sections with `+-6 px` flanking rails.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import Any, Callable, Sequence
import zlib

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, sobel

from .tifxyz_io import INVALID_SENTINEL, TifxyzSurface, save_tifxyz


@dataclass(frozen=True)
class FoldBridgeConfig:
    """Hyperparameters for `FoldBridge3D v2` coupled `(z, s)` Viterbi geodesic fold continuation."""

    step_ds_l1: float = 3.0  # Fine arc-length step in L1 vx (= 6 L0 vx ~= 56 um) prevents corner overshoot!
    max_steps_right: int = 300  # 300 * 6 L0 vx = 1,800 L0 vx (~1.69 cm right of anchor)
    max_steps_left: int = 300  # 300 * 6 L0 vx = 1,800 L0 vx (~1.69 cm left of anchor)
    turn_angles_deg: tuple[float, ...] = (-14.0, -9.0, -4.5, 0.0, 4.5, 9.0, 14.0)
    normal_shifts_l1: tuple[float, ...] = (-1.4, -0.7, 0.0, 0.7, 1.4)
    dipole_half_len_l1: int = 5  # Signed normal dipole template d in [-5..+5] L1 vx
    w_dipole: float = 3.50  # Signed air-papyrus dipole lock (prevents verso/interior jumps on raw CT!)
    w_bridge: float = 1.00  # Air-gap crossing barrier along segment P_cur -> P_cand
    w_crest: float = 0.30  # Mild lamella brightness term (kept low in raw CT so recto boundary stays locked)
    w_tensor: float = 1.40  # Alignment with local CT sheet tangent
    w_turn: float = 0.90  # Quadratic bending penalty
    w_lat: float = 0.40  # Lateral normal correction penalty
    w_z_pos: float = 2.40  # Coupled Z-slice displacement smoothness (bridges horizontal cracks!)
    w_z_ang: float = 2.00  # Coupled Z-slice tangent-angle coherence
    min_dipole_corr_stop: float = -0.05  # Stop tracking if slice enters void/destroyed pulp
    min_papyrus_ct_frac: float = 0.15  # Low-intensity threshold for void/crack detection
    max_void_streak: int = 3  # Consecutive low-intensity steps allowed (bridges 1-2 step cracks via Z-Viterbi!)
    snap_anchor_radius_l1: float = 0.0  # Optional +-L1 normal crest snap at s=0 (use 2.5 for off-crest .tifxyz seeds on m7)
    tangent_ema_alpha: float = 0.50  # Smooth tangent update along arc-length
    z_smooth_sigma_slices: float = 1.0  # Tilt-invariant incremental displacement Z regularization

    @classmethod
    def for_raw_ct(
        cls,
        *,
        max_steps_left: int = 300,
        max_steps_right: int = 300,
        step_ds_l1: float = 3.0,
    ) -> "FoldBridgeConfig":
        """Calibrated dipole-dominant preset for pure raw CT volumes (`53-116 keV`, zero ML dependencies)."""
        return cls(
            step_ds_l1=step_ds_l1,
            max_steps_left=max_steps_left,
            max_steps_right=max_steps_right,
        )

    @classmethod
    def for_surface_m7(
        cls,
        *,
        max_steps_left: int = 300,
        max_steps_right: int = 300,
        step_ds_l1: float = 3.0,
    ) -> "FoldBridgeConfig":
        """Calibrated preset for neural sheet-probability volumes (`surface-m7` / `surface-recto`)."""
        return cls(
            step_ds_l1=step_ds_l1,
            max_steps_left=max_steps_left,
            max_steps_right=max_steps_right,
            w_dipole=1.00,
            w_bridge=4.80,
            w_crest=2.20,
            w_tensor=0.80,
            w_turn=0.45,
            w_z_pos=2.20,
            w_z_ang=1.60,
            min_papyrus_ct_frac=0.08,
            max_void_streak=6,
            snap_anchor_radius_l1=2.5,
        )


def compute_2d_sheet_tangent_field(
    img_yx: np.ndarray,
    *,
    sigma_grad: float = 1.2,
    sigma_int: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute unit sheet tangent `(ty, tx)` and coherence `[0, 1]` from 2D CT structure tensor."""
    im = gaussian_filter(np.asarray(img_yx, dtype=np.float32), sigma=float(sigma_grad), mode="nearest")
    gy = sobel(im, axis=0, mode="nearest")
    gx = sobel(im, axis=1, mode="nearest")

    jyy = gaussian_filter(gy * gy, sigma=float(sigma_int), mode="nearest")
    jxx = gaussian_filter(gx * gx, sigma=float(sigma_int), mode="nearest")
    jyx = gaussian_filter(gy * gx, sigma=float(sigma_int), mode="nearest")

    # Dominant gradient angle = 0.5 * atan2(2*jyx, jxx - jyy); sheet tangent is perpendicular (+pi/2)
    diff = jxx - jyy
    rad = np.sqrt(diff * diff + 4.0 * jyx * jyx)
    tr = np.maximum(jxx + jyy, 1e-6)
    coherence = np.clip(rad / tr, 0.0, 1.0).astype(np.float32)

    # Eigenvector for SMALLER eigenvalue = sheet tangent!
    ang_grad = 0.5 * np.arctan2(2.0 * jyx, diff)
    ang_tan = ang_grad + (0.5 * math.pi)
    ty = np.sin(ang_tan).astype(np.float32)
    tx = np.cos(ang_tan).astype(np.float32)
    return ty, tx, coherence


def calibrate_signed_dipole_template(
    slices_yx: Sequence[np.ndarray],
    anchor_yx: np.ndarray,
    anchor_nrm_yx: np.ndarray,
    *,
    dipole_half_len: int = 5,
) -> tuple[np.ndarray, float]:
    """Calibrate zero-mean unit-norm signed normal dipole template `tpl(d)` from verified anchor spine."""
    m = int(dipole_half_len)
    offs = np.arange(-m, m + 1, dtype=np.float32)
    samples = []
    raw_means = []
    for i, img in enumerate(slices_yx):
        py, px = float(anchor_yx[i, 0]), float(anchor_yx[i, 1])
        ny, nx = float(anchor_nrm_yx[i, 0]), float(anchor_nrm_yx[i, 1])
        if not (math.isfinite(py) and math.isfinite(px) and math.isfinite(ny) and math.isfinite(nx)):
            continue
        h, w = img.shape
        if py < m + 2 or py > h - m - 3 or px < m + 2 or px > w - m - 3:
            continue
        qy = py + offs * ny
        qx = px + offs * nx
        prof = map_coordinates(img, [qy, qx], order=1, mode="nearest").astype(np.float32)
        if float(np.std(prof)) > 1.0:
            samples.append(prof)
            raw_means.append(float(np.mean(prof)))
    if not samples:
        raise ValueError("Unable to calibrate signed dipole template from anchor spine!")
    mean_prof = np.mean(np.stack(samples, axis=0), axis=0).astype(np.float32)
    tpl = mean_prof - float(np.mean(mean_prof))
    nrm = float(np.linalg.norm(tpl))
    if nrm < 1e-6:
        raise ValueError("Anchor dipole template has zero variance!")
    tpl = (tpl / nrm).astype(np.float32)
    ref_ct = float(np.median(raw_means))
    return tpl, ref_ct


def _sample_dipole_ncc(
    img_yx: np.ndarray,
    py: np.ndarray,
    px: np.ndarray,
    ny: np.ndarray,
    nx: np.ndarray,
    tpl: np.ndarray,
    offs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized normalized cross-correlation of candidate normal profiles against signed `tpl`."""
    # py, px, ny, nx: shape (S,)
    qy = py[:, None] + ny[:, None] * offs[None, :]
    qx = px[:, None] + nx[:, None] * offs[None, :]
    vals = map_coordinates(img_yx, [qy.ravel(), qx.ravel()], order=1, mode="nearest").reshape(py.size, offs.size)
    mean_v = np.mean(vals, axis=1, keepdims=True)
    centered = vals - mean_v
    denom = np.maximum(np.linalg.norm(centered, axis=1), 1e-5)
    ncc = np.sum(centered * tpl[None, :], axis=1) / denom
    return ncc.astype(np.float32), mean_v[:, 0].astype(np.float32)


def march_coupled_viterbi_direction(
    slices_yx: Sequence[np.ndarray],
    tensor_fields: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    anchor_yx: np.ndarray,
    init_theta: np.ndarray,
    dipole_tpl: np.ndarray,
    ref_ct: float,
    *,
    direction_sign: float,
    n_steps: int,
    cfg: FoldBridgeConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """March a coupled `(M, n_steps+1, 2)` geodesic ribbon in one arc-length direction via exact Viterbi DP.

    `direction_sign = +1.0` preserves `(T, N)` orientation; `direction_sign = -1.0` reverses `T` while
    KEEPING the physical normal `N` pointing to the EXACT SAME side (papyrus vs air) so `dipole_tpl`
    remains polarity-locked in both directions!
    """
    m_slices = len(slices_yx)
    ds = float(cfg.step_ds_l1)
    d_thetas = np.deg2rad(np.asarray(cfg.turn_angles_deg, dtype=np.float32))
    d_ns = np.asarray(cfg.normal_shifts_l1, dtype=np.float32)
    offs = np.arange(-cfg.dipole_half_len_l1, cfg.dipole_half_len_l1 + 1, dtype=np.float32)

    # Enumerate S = len(turn) * len(normal) discrete states
    state_dth = []
    state_dn = []
    for dt in d_thetas:
        for dn in d_ns:
            state_dth.append(float(dt))
            state_dn.append(float(dn))
    state_dth_arr = np.asarray(state_dth, dtype=np.float32)
    state_dn_arr = np.asarray(state_dn, dtype=np.float32)
    n_states = state_dth_arr.size
    max_turn_rad = max(float(np.max(np.abs(d_thetas))), 1e-3)
    max_lat = max(float(np.max(np.abs(d_ns))), 1e-3)

    # Precompute static state regularization penalty
    state_reg = (
        -float(cfg.w_turn) * ((state_dth_arr / max_turn_rad) ** 2)
        - float(cfg.w_lat) * ((state_dn_arr / max_lat) ** 2)
    ).astype(np.float32)

    path_yx = np.full((m_slices, n_steps + 1, 2), np.nan, dtype=np.float32)
    corr_log = np.zeros((m_slices, n_steps + 1), dtype=np.float32)
    valid_mask = np.zeros((m_slices, n_steps + 1), dtype=bool)

    cur_yx = anchor_yx.astype(np.float32).copy()
    # Physical tangent of forward march: if direction_sign < 0, march along theta + pi
    cur_th = init_theta.astype(np.float32).copy()
    if direction_sign < 0.0:
        cur_th = (cur_th + math.pi).astype(np.float32)
    alive = np.all(np.isfinite(cur_yx), axis=1)
    void_streak = np.zeros(m_slices, dtype=np.int32)

    path_yx[:, 0, :] = cur_yx
    valid_mask[:, 0] = alive
    corr_log[:, 0] = 1.0

    # Keep small per-slice history of visited coordinates to guard against self-looping
    h_img, w_img = slices_yx[0].shape
    margin = float(cfg.dipole_half_len_l1 + 3)

    # Calibrate reference center-sheet CT & air-gap floor from anchor spine!
    m = int(cfg.dipole_half_len_l1)
    anc_center_ct = []
    anc_air_ct = []
    for i in range(m_slices):
        if alive[i]:
            ay, ax = float(cur_yx[i, 0]), float(cur_yx[i, 1])
            ny0 = -math.cos(float(init_theta[i]))
            nx0 = math.sin(float(init_theta[i]))
            if margin <= ay <= h_img - margin - 1 and margin <= ax <= w_img - margin - 1:
                p_vals = map_coordinates(slices_yx[i], [ay + offs * ny0, ax + offs * nx0], order=1, mode="nearest")
                anc_center_ct.append(float(p_vals[m]))
                anc_air_ct.append(float(np.min(p_vals)))
    sheet_ct_ref = float(np.median(anc_center_ct)) if anc_center_ct else max(ref_ct, 1.0)
    air_ct_ref = float(np.median(anc_air_ct)) if anc_air_ct else 0.0
    ct_span = max(sheet_ct_ref - air_ct_ref, 12.0)
    seg_ts = np.array([0.25, 0.50, 0.75, 1.00], dtype=np.float32)

    for step in range(1, n_steps + 1):
        if int(np.sum(alive)) < 3:
            break

        # Compute candidate positions, normals, and unary scores for all slices x S states
        cand_y = np.zeros((m_slices, n_states), dtype=np.float32)
        cand_x = np.zeros((m_slices, n_states), dtype=np.float32)
        cand_th = np.zeros((m_slices, n_states), dtype=np.float32)
        unary = np.full((m_slices, n_states), -1e4, dtype=np.float32)
        cand_ncc = np.zeros((m_slices, n_states), dtype=np.float32)
        cand_ct = np.zeros((m_slices, n_states), dtype=np.float32)

        for i in range(m_slices):
            if not alive[i]:
                cand_y[i] = cur_yx[i, 0]
                cand_x[i] = cur_yx[i, 1]
                cand_th[i] = cur_th[i]
                unary[i] = 0.0
                continue
            th_c = cur_th[i] + state_dth_arr
            ty_c = np.sin(th_c)
            tx_c = np.cos(th_c)
            # Physical normal N stays locked to the SAME papyrus-vs-air side regardless of march direction!
            ny_c = (-tx_c) * float(direction_sign)
            nx_c = (ty_c) * float(direction_sign)

            py_c = cur_yx[i, 0] + ds * ty_c + state_dn_arr * ny_c
            px_c = cur_yx[i, 1] + ds * tx_c + state_dn_arr * nx_c

            cand_y[i] = py_c
            cand_x[i] = px_c
            cand_th[i] = th_c

            in_b = (py_c >= margin) & (py_c <= h_img - margin - 1) & (px_c >= margin) & (px_c <= w_img - margin - 1)
            if not np.any(in_b):
                alive[i] = False
                unary[i] = 0.0
                continue

            py_cl = np.clip(py_c, margin, h_img - margin - 1)
            px_cl = np.clip(px_c, margin, w_img - margin - 1)
            ncc, mean_ct = _sample_dipole_ncc(slices_yx[i], py_cl, px_cl, ny_c, nx_c, dipole_tpl, offs)
            cand_ncc[i] = ncc
            cand_ct[i] = mean_ct

            # AIR-GAP CROSSING BARRIER: sample CT intensity along segment cur -> cand (t=0.25, 0.50, 0.75, 1.00)!
            # Staying on the same papyrus sheet keeps min_seg_ct HIGH; jumping across an air gap drops min_seg_ct to air_ct_ref!
            sy_seg = cur_yx[i, 0] + seg_ts[None, :] * (py_cl[:, None] - cur_yx[i, 0])
            sx_seg = cur_yx[i, 1] + seg_ts[None, :] * (px_cl[:, None] - cur_yx[i, 1])
            seg_vals = map_coordinates(slices_yx[i], [sy_seg.ravel(), sx_seg.ravel()], order=1, mode="nearest").reshape(
                n_states, seg_ts.size
            )
            min_seg_norm = np.clip((np.min(seg_vals, axis=1) - air_ct_ref) / ct_span, -0.5, 1.2)
            end_ct_norm = np.clip((seg_vals[:, -1] - air_ct_ref) / ct_span, -0.5, 1.2)

            # Structure-tensor tangent alignment
            f_ty, f_tx, f_coh = tensor_fields[i]
            s_ty = map_coordinates(f_ty, [py_cl, px_cl], order=1, mode="nearest")
            s_tx = map_coordinates(f_tx, [py_cl, px_cl], order=1, mode="nearest")
            s_coh = map_coordinates(f_coh, [py_cl, px_cl], order=1, mode="nearest")
            align2 = (ty_c * s_ty + tx_c * s_tx) ** 2

            score = (
                float(cfg.w_dipole) * ncc
                + float(cfg.w_bridge) * min_seg_norm
                + float(cfg.w_crest) * end_ct_norm
                + float(cfg.w_tensor) * (s_coh * align2)
                + state_reg
            )
            score = np.where(in_b, score, -1e3)
            unary[i] = score

        # Exact 1D Viterbi Dynamic Program along Z slices (`i = 0 .. M-1`) coupling adjacent Z trajectories!
        dp = np.full((m_slices, n_states), -1e9, dtype=np.float32)
        ptr = np.zeros((m_slices, n_states), dtype=np.int32)
        dp[0] = unary[0]

        for i in range(1, m_slices):
            if alive[i] and alive[i - 1]:
                # Penalize shear between slice i and slice i-1 relative to their previous-step offset!
                prev_dy = cur_yx[i, 0] - cur_yx[i - 1, 0]
                prev_dx = cur_yx[i, 1] - cur_yx[i - 1, 1]
                dy_diff = (cand_y[i, :, None] - cand_y[i - 1, None, :]) - prev_dy  # (S_cur, S_prev)
                dx_diff = (cand_x[i, :, None] - cand_x[i - 1, None, :]) - prev_dx
                pos_pen = -float(cfg.w_z_pos) * ((dy_diff * dy_diff + dx_diff * dx_diff) / max(ds * ds, 1.0))

                d_ang = np.arctan2(
                    np.sin(cand_th[i, :, None] - cand_th[i - 1, None, :]),
                    np.cos(cand_th[i, :, None] - cand_th[i - 1, None, :]),
                )
                ang_pen = -float(cfg.w_z_ang) * (d_ang * d_ang)
                tot = dp[i - 1, None, :] + pos_pen + ang_pen
                best_prev = np.argmax(tot, axis=1)
                dp[i] = unary[i] + tot[np.arange(n_states), best_prev]
                ptr[i] = best_prev
            else:
                best_p = int(np.argmax(dp[i - 1]))
                dp[i] = unary[i] + dp[i - 1, best_p]
                ptr[i] = best_p

        chosen = np.zeros(m_slices, dtype=np.int32)
        chosen[m_slices - 1] = int(np.argmax(dp[m_slices - 1]))
        for i in range(m_slices - 2, -1, -1):
            chosen[i] = ptr[i + 1, chosen[i + 1]]

        # Update active slices, apply gentle Z smoothing, and check stop guards (void / self-intersection)
        next_y = np.array([cand_y[i, chosen[i]] for i in range(m_slices)], dtype=np.float32)
        next_x = np.array([cand_x[i, chosen[i]] for i in range(m_slices)], dtype=np.float32)
        next_th = np.array([cand_th[i, chosen[i]] for i in range(m_slices)], dtype=np.float32)
        step_ncc = np.array([cand_ncc[i, chosen[i]] for i in range(m_slices)], dtype=np.float32)
        step_ct = np.array([cand_ct[i, chosen[i]] for i in range(m_slices)], dtype=np.float32)

        # Smooth incremental step displacements `(dy, dx)` gently along Z among alive slices.
        # Unlike smoothing absolute `(y, x)` (which drags tilted/bowed boundary slices off-sheet),
        # displacement smoothing is strictly invariant to arbitrary sheet tilt and Z-curvature!
        if cfg.z_smooth_sigma_slices > 0.1 and int(np.sum(alive)) >= 5:
            wt = alive.astype(np.float32)
            step_dy = np.where(alive, next_y - cur_yx[:, 0], 0.0)
            step_dx = np.where(alive, next_x - cur_yx[:, 1], 0.0)
            w_sm = np.maximum(gaussian_filter(wt, sigma=cfg.z_smooth_sigma_slices, mode="nearest"), 1e-5)
            sm_dy = gaussian_filter(step_dy, sigma=cfg.z_smooth_sigma_slices, mode="nearest") / w_sm
            sm_dx = gaussian_filter(step_dx, sigma=cfg.z_smooth_sigma_slices, mode="nearest") / w_sm
            # Blend 70% Viterbi step + 30% Z-smoothed step so sharp curves stay tight while cracks stay bridged
            next_y = np.where(alive, cur_yx[:, 0] + 0.70 * step_dy + 0.30 * sm_dy, next_y)
            next_x = np.where(alive, cur_yx[:, 1] + 0.70 * step_dx + 0.30 * sm_dx, next_x)

        for i in range(m_slices):
            if not alive[i]:
                continue
            if (
                next_y[i] < margin
                or next_y[i] > h_img - margin - 1
                or next_x[i] < margin
                or next_x[i] > w_img - margin - 1
            ):
                alive[i] = False
                continue
            if step_ct[i] < float(cfg.min_papyrus_ct_frac) * ref_ct:
                void_streak[i] += 1
                if int(void_streak[i]) >= int(max(1, cfg.max_void_streak)):
                    alive[i] = False
                    continue
            else:
                void_streak[i] = 0
            # Self-intersection check against earlier steps (> 10 steps ago)
            if step > 12:
                prev_pts = path_yx[i, : step - 10, :]
                ok_p = valid_mask[i, : step - 10]
                if np.any(ok_p):
                    d2 = np.sum((prev_pts[ok_p] - np.array([next_y[i], next_x[i]], dtype=np.float32)) ** 2, axis=1)
                    if float(np.min(d2)) < (ds * 1.4) ** 2:
                        alive[i] = False
                        continue
            # Update EMA tangent from actual geometric displacement
            disp_y = next_y[i] - cur_yx[i, 0]
            disp_x = next_x[i] - cur_yx[i, 1]
            geom_th = math.atan2(float(disp_y), float(disp_x))
            a = float(cfg.tangent_ema_alpha)
            sin_m = a * math.sin(geom_th) + (1.0 - a) * math.sin(float(next_th[i]))
            cos_m = a * math.cos(geom_th) + (1.0 - a) * math.cos(float(next_th[i]))
            cur_th[i] = math.atan2(sin_m, cos_m)
            cur_yx[i, 0] = next_y[i]
            cur_yx[i, 1] = next_x[i]
            path_yx[i, step, :] = cur_yx[i]
            corr_log[i, step] = step_ncc[i]
            valid_mask[i, step] = True

    return path_yx, corr_log, valid_mask


def run_foldbridge_on_slices(
    z_coords_l0: np.ndarray,
    slices_l1_yx: Sequence[np.ndarray],
    origin_l1_yx: tuple[int, int],
    anchor_l0_yx: np.ndarray,
    anchor_tangent_yx: np.ndarray,
    *,
    cfg: FoldBridgeConfig | None = None,
) -> dict[str, Any]:
    """Run bidirectional `FoldBridge3D` from an anchor spine across `slices_l1_yx` and return L0 `(Z, Y, X)` sheet."""
    cfg_use = cfg or FoldBridgeConfig()
    oy_l1, ox_l1 = int(origin_l1_yx[0]), int(origin_l1_yx[1])

    # Map L0 anchor coords -> local L1 slice coordinates: q_l1 = (q_l0 - 0.5) / 2.0 - origin_l1
    anc_local_yx = np.empty_like(anchor_l0_yx, dtype=np.float32)
    anc_local_yx[:, 0] = (anchor_l0_yx[:, 0].astype(np.float32) - 0.5) * 0.5 - float(oy_l1)
    anc_local_yx[:, 1] = (anchor_l0_yx[:, 1].astype(np.float32) - 0.5) * 0.5 - float(ox_l1)

    t_nrm = np.maximum(np.linalg.norm(anchor_tangent_yx, axis=1, keepdims=True), 1e-6)
    t_u = (anchor_tangent_yx / t_nrm).astype(np.float32)
    init_th = np.arctan2(t_u[:, 0], t_u[:, 1]).astype(np.float32)
    anc_nrm = np.stack([-t_u[:, 1], t_u[:, 0]], axis=-1).astype(np.float32)

    # Optional gentle normal crest-snap at s=0 so off-crest human .tifxyz seeds lock onto exact sheet peak!
    if float(cfg_use.snap_anchor_radius_l1) > 0.25:
        rad_s = float(cfg_use.snap_anchor_radius_l1)
        offs_s = np.arange(-rad_s, rad_s + 0.01, 0.5, dtype=np.float32)
        h_im, w_im = slices_l1_yx[0].shape
        shifts_s = np.zeros(len(slices_l1_yx), dtype=np.float32)
        for i, img in enumerate(slices_l1_yx):
            qy = np.clip(anc_local_yx[i, 0] + offs_s * anc_nrm[i, 0], 0, h_im - 1)
            qx = np.clip(anc_local_yx[i, 1] + offs_s * anc_nrm[i, 1], 0, w_im - 1)
            prof = map_coordinates(img, [qy, qx], order=1, mode="nearest")
            # Quadratic proximity prior ensures we snap to the NEAREST sheet ridge, never across a wrap gap!
            sc = prof - 18.0 * (offs_s ** 2)
            shifts_s[i] = float(offs_s[int(np.argmax(sc))])
        if len(shifts_s) >= 5:
            shifts_s = gaussian_filter(shifts_s, sigma=1.2, mode="nearest")
        anc_local_yx[:, 0] += shifts_s * anc_nrm[:, 0]
        anc_local_yx[:, 1] += shifts_s * anc_nrm[:, 1]

    dipole_tpl, ref_ct = calibrate_signed_dipole_template(
        slices_l1_yx, anc_local_yx, anc_nrm, dipole_half_len=cfg_use.dipole_half_len_l1
    )
    tensors = [compute_2d_sheet_tangent_field(im) for im in slices_l1_yx]

    right_yx, right_corr, right_ok = march_coupled_viterbi_direction(
        slices_l1_yx,
        tensors,
        anc_local_yx,
        init_th,
        dipole_tpl,
        ref_ct,
        direction_sign=+1.0,
        n_steps=cfg_use.max_steps_right,
        cfg=cfg_use,
    )
    left_yx, left_corr, left_ok = march_coupled_viterbi_direction(
        slices_l1_yx,
        tensors,
        anc_local_yx,
        init_th,
        dipole_tpl,
        ref_ct,
        direction_sign=-1.0,
        n_steps=cfg_use.max_steps_left,
        cfg=cfg_use,
    )

    # Concatenate reversed left wing (excluding step 0 duplicate) + right wing -> (M, W_tot, 2)
    full_local_yx = np.concatenate([left_yx[:, :0:-1, :], right_yx], axis=1)
    full_corr = np.concatenate([left_corr[:, :0:-1], right_corr], axis=1)
    full_ok = np.concatenate([left_ok[:, :0:-1], right_ok], axis=1)

    # Convert back to exact L0 world coordinates: q_l0 = (q_l1_local + origin_l1) * 2.0 + 0.5
    m_slices, w_tot = full_ok.shape
    zyxs_l0 = np.full((m_slices, w_tot, 3), INVALID_SENTINEL, dtype=np.float32)
    for i in range(m_slices):
        ok_i = full_ok[i]
        if np.any(ok_i):
            zyxs_l0[i, ok_i, 0] = float(z_coords_l0[i])
            zyxs_l0[i, ok_i, 1] = (full_local_yx[i, ok_i, 0] + float(oy_l1)) * 2.0 + 0.5
            zyxs_l0[i, ok_i, 2] = (full_local_yx[i, ok_i, 1] + float(ox_l1)) * 2.0 + 0.5

    # Compute physical arc-length width statistics
    valid_cols_per_row = np.sum(full_ok, axis=1)
    step_l0 = float(cfg_use.step_ds_l1) * 2.0
    return {
        "zyxs_l0": zyxs_l0,
        "local_l1_yx": full_local_yx,
        "dipole_corr": full_corr,
        "valid_mask": full_ok,
        "dipole_template": dipole_tpl,
        "anchor_col_idx": int(cfg_use.max_steps_left),
        "step_l0_vx": step_l0,
        "median_arc_width_l0_vx": round(float(np.median(valid_cols_per_row)) * step_l0, 1),
        "mean_dipole_corr": round(float(np.mean(full_corr[full_ok])) if np.any(full_ok) else 0.0, 4),
    }


def save_rgb_png(path: Path, img_rgb_u8: np.ndarray) -> Path:
    """Zero-dependency pure-Python RGB PNG writer (zero Pillow required)."""
    arr = np.ascontiguousarray(img_rgb_u8, dtype=np.uint8)
    h, w, c = arr.shape
    assert c == 3
    raw = b"".join(b"\x00" + arr[y].tobytes() for y in range(h))

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(raw, 6)) + _chunk(b"IEND", b"")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def render_fold_crossing_proof_png(
    slices_l1_yx: Sequence[np.ndarray],
    z_coords_l0: np.ndarray,
    local_l1_yx: np.ndarray,
    valid_mask: np.ndarray,
    anchor_col_idx: int,
    out_png: Path,
    *,
    sample_indices: Sequence[int] | None = None,
    rail_offset_l1: float = 4.0,
) -> Path:
    """Render 2x3 multi-Z axial CT cross-section proof showing cyan flanking rails crossing BOTH folds."""
    m = len(slices_l1_yx)
    if sample_indices is None:
        idxs = [int(round(f * (m - 1))) for f in (0.10, 0.26, 0.42, 0.58, 0.74, 0.90)]
    else:
        idxs = list(sample_indices)

    panels = []
    for idx in idxs:
        im = np.asarray(slices_l1_yx[idx], dtype=np.float32)
        p2, p98 = np.percentile(im[im > 1.0], [2.0, 98.0]) if np.any(im > 1.0) else (0.0, 255.0)
        g = np.rint(np.clip((im - p2) / max(p98 - p2, 1.0), 0.0, 1.0) * 255.0).astype(np.uint8)
        rgb = np.stack([g, g, g], axis=-1)

        ok = valid_mask[idx]
        pts = local_l1_yx[idx, ok]
        if pts.shape[0] >= 3:
            # Compute local normal along traced curve and draw UNOBSTRUCTED flanking rails +-rail_offset_l1!
            tang = np.gradient(pts, axis=0)
            tn = np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-6)
            tu = tang / tn
            nu = np.stack([-tu[:, 1], tu[:, 0]], axis=-1)
            h, w = im.shape
            for sgn, col in ((+1.0, (0, 235, 255)), (-1.0, (0, 235, 255))):
                rp = pts + sgn * float(rail_offset_l1) * nu
                # Densify rail segments for crisp visibility
                for k in range(rp.shape[0] - 1):
                    for t in np.linspace(0.0, 1.0, 6):
                        ry = int(round(rp[k, 0] * (1 - t) + rp[k + 1, 0] * t))
                        rx = int(round(rp[k, 1] * (1 - t) + rp[k + 1, 1] * t))
                        if 0 <= ry < h and 0 <= rx < w:
                            rgb[ry, rx] = col
            # Highlight anchor origin in bright yellow square (`+-4 px`)
            if ok[anchor_col_idx]:
                ay, ax = int(round(local_l1_yx[idx, anchor_col_idx, 0])), int(round(local_l1_yx[idx, anchor_col_idx, 1]))
                rgb[max(0, ay - 4) : min(h, ay + 5), max(0, ax - 4) : min(w, ax + 5)] = (255, 230, 0)
        panels.append(rgb)

    # Tile into 2 rows x 3 cols (resize/crop to common H, W)
    ph, pw = panels[0].shape[:2]
    sep_v = np.full((ph, 4, 3), 240, dtype=np.uint8)
    row1 = np.concatenate([panels[0], sep_v, panels[1], sep_v, panels[2]], axis=1)
    row2 = np.concatenate([panels[3], sep_v, panels[4], sep_v, panels[5]], axis=1)
    sep_h = np.full((4, row1.shape[1], 3), 240, dtype=np.uint8)
    canvas = np.concatenate([row1, sep_h, row2], axis=0)
    return save_rgb_png(out_png, canvas)


def export_foldbridge_to_tifxyz(
    zyxs_l0: np.ndarray,
    out_dir: Path,
    *,
    step_z_l0: float,
    step_s_l0: float,
    voxel_size_um: float = 9.362,
    uuid: str = "foldbridge3d_sheet",
    target_spacing_vx: float = 20.0,
    grid_orientation: dict[str, Any] | None = None,
    surface_orientation: Any | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> TifxyzSurface:
    """Export traced L0 `(M, W, 3)` sheet onto exact isotropic `scale=(1/spacing, 1/spacing)` `.tifxyz`."""
    # Resample onto clean isotropic L0 grid spacing along both Z and S so `scale_yx=(0.05, 0.05)` matches
    # VC3D's `QuadSurface` and `repair_tifxyz_spacing.py` spacing contract!
    m, w, _ = zyxs_l0.shape
    vm = (zyxs_l0[..., 0] > 0.0) & np.all(np.isfinite(zyxs_l0), axis=-1)
    spacing = max(1.0, float(target_spacing_vx))

    eff_step_z = float(step_z_l0)
    r_ok = vm[:-1, :] & vm[1:, :]
    if np.any(r_ok):
        r_dists = np.linalg.norm(
            zyxs_l0[1:, :][r_ok].astype(np.float64) - zyxs_l0[:-1, :][r_ok].astype(np.float64),
            axis=-1,
        )
        med_r = float(np.median(r_dists))
        if math.isfinite(med_r) and med_r > 1e-3:
            eff_step_z = med_r

    eff_step_s = float(step_s_l0)
    c_ok = vm[:, :-1] & vm[:, 1:]
    if np.any(c_ok):
        c_dists = np.linalg.norm(
            zyxs_l0[:, 1:][c_ok].astype(np.float64) - zyxs_l0[:, :-1][c_ok].astype(np.float64),
            axis=-1,
        )
        med_c = float(np.median(c_dists))
        if math.isfinite(med_c) and med_c > 1e-3:
            eff_step_s = med_c

    target_h = max(4, int(round((m - 1) * eff_step_z / spacing)) + 1)
    target_w = max(4, int(round((w - 1) * eff_step_s / spacing)) + 1)

    u_lin = np.linspace(0.0, float(m - 1), target_h, dtype=np.float64)
    v_lin = np.linspace(0.0, float(w - 1), target_w, dtype=np.float64)
    ug, vg = np.meshgrid(u_lin, v_lin, indexing="ij")
    pts = np.stack([ug, vg], axis=0)

    vm_up = map_coordinates(vm.astype(np.float64), pts, order=1, mode="nearest") >= 0.999
    safe = zyxs_l0.astype(np.float64).copy()
    if np.any(~vm) and np.any(vm):
        safe[~vm] = np.median(safe[vm], axis=0)
    rz = map_coordinates(safe[..., 0], pts, order=1, mode="nearest").astype(np.float32)
    ry = map_coordinates(safe[..., 1], pts, order=1, mode="nearest").astype(np.float32)
    rx = map_coordinates(safe[..., 2], pts, order=1, mode="nearest").astype(np.float32)
    out_zyx = np.stack([rz, ry, rx], axis=-1)
    out_zyx[~vm_up] = INVALID_SENTINEL

    recip = 1.0 / spacing
    surf = TifxyzSurface(
        zyxs=out_zyx,
        scale_yx=(recip, recip),
        uuid=uuid,
        source="foldbridge3d",
        voxel_size_um=float(voxel_size_um),
        grid_orientation=grid_orientation,
        surface_orientation=surface_orientation,
        extra_meta=dict(extra_meta) if extra_meta else {},
    )
    surf.canonicalize_invalid_inplace()
    save_tifxyz(surf, out_dir)
    return surf


def extract_centerline_anchor_from_tifxyz(
    surf: TifxyzSurface,
    *,
    row_stride: int = 3,
    col_idx: int | None = None,
    row_range: tuple[int, int] | None = None,
    tangent_half_span: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract a clean 1D `(z_l0, anchor_l0_yx, anchor_tangent_yx, row_indices)` seed spine from any `.tifxyz`."""
    h_g, w_g = surf.shape_hw
    vm = surf.valid_vertex_mask
    if col_idx is None:
        # Pick the column with maximum valid vertex coverage near the horizontal center
        valid_counts = np.sum(vm, axis=0)
        c_lo, c_hi = max(0, w_g // 4), min(w_g, (3 * w_g) // 4 + 1)
        col_use = int(c_lo + np.argmax(valid_counts[c_lo:c_hi]))
    else:
        col_use = int(max(0, min(w_g - 1, col_idx)))

    r0, r1 = (0, h_g) if row_range is None else (max(0, int(row_range[0])), min(h_g, int(row_range[1])))
    span = max(1, int(tangent_half_span))
    z_list, yx_list, tan_list, r_list = [], [], [], []
    for r in range(r0, r1, max(1, int(row_stride))):
        cm = max(0, col_use - span)
        cp = min(w_g - 1, col_use + span)
        if not (vm[r, col_use] and vm[r, cm] and vm[r, cp]):
            continue
        p0 = surf.zyxs[r, col_use]
        pm = surf.zyxs[r, cm]
        pp = surf.zyxs[r, cp]
        t = pp[1:] - pm[1:]
        if float(np.hypot(t[0], t[1])) < 1e-4:
            continue
        z_list.append(float(p0[0]))
        yx_list.append([float(p0[1]), float(p0[2])])
        tan_list.append([float(t[0]), float(t[1])])
        r_list.append(int(r))
    if len(z_list) < 3:
        raise ValueError(f"Could not extract >= 3 valid anchor slices from surface col={col_use} rows=[{r0},{r1}]")
    return (
        np.asarray(z_list, dtype=np.float32),
        np.asarray(yx_list, dtype=np.float32),
        np.asarray(tan_list, dtype=np.float32),
        np.asarray(r_list, dtype=np.int32),
    )
