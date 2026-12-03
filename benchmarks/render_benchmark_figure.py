#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 HoloSnap & HoloField Contributors
"""Render publication-grade multi-scroll comparison figure (`docs/benchmark_foldbridge_vs_baselines.png`).

Reads the verified JSON receipt from `benchmarks/public_multiscroll_benchmark.py` and the
saved mid-Z axial visual overlays (`--visual-dump-dir`) to render a crisp 2-row figure:
  - Row 1 (4 panels): Real axial cross-sections across 4 diverse public scrolls & energy
    regimes showing Human GT (Red), Severed Fold/Crack Gap (Yellow), Planar Extrapolation
    (Orange dashed), Naive Greedy Peak-Follower (Magenta), and FoldBridge3D v3.1 (Cyan).
  - Row 2 (3 panels): Grouped quantitative bar charts (Median 3D Error, Bridge Success Rate,
    and Sheet-Jump Rate) directly plotted from the verified JSON benchmark receipt.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parent.parent

# Colorblind-safe, high-contrast publication palette
COL_BG = (255, 255, 255)
COL_CARD_BG = (248, 250, 252)
COL_BORDER = (203, 213, 225)
COL_TEXT = (15, 23, 42)
COL_MUTED = (71, 85, 105)
COL_GRID = (226, 232, 240)

COL_GT = (239, 68, 68)          # Red
COL_GAP = (250, 204, 21)        # Amber/Yellow
COL_PLANAR = (249, 115, 22)     # Orange
COL_GREEDY = (192, 38, 211)     # Magenta
COL_FB = (6, 182, 212)          # Cyan (overlay)
COL_FB_BAR = (8, 145, 178)      # Deep Cyan-Teal (bars on light bg)


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType sans-serif font across Windows, Linux, and macOS."""
    candidates = (
        [
            "segoeuib.ttf",
            "arialbd.ttf",
            "DejaVuSans-Bold.ttf",
            "LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "segoeui.ttf",
            "arial.ttf",
            "DejaVuSans.ttf",
            "LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    win_fonts = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    for name in candidates:
        paths = [Path(name)]
        if not Path(name).is_absolute():
            paths.append(win_fonts / name)
        for p in paths:
            if p.is_file():
                try:
                    return ImageFont.truetype(str(p), size=size)
                except OSError:
                    continue
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts_xy: Sequence[tuple[float, float]],
    color: tuple[int, int, int],
    width: int = 3,
    *,
    dashed: bool = False,
) -> None:
    if len(pts_xy) < 2:
        return
    if not dashed:
        draw.line(list(pts_xy), fill=color, width=width, joint="curve")
        return
    # Crisp dashed polyline in screen-pixel arc-length
    dash_on, dash_off = 10.0, 6.0
    carry = 0.0
    drawing = True
    for i in range(len(pts_xy) - 1):
        x0, y0 = pts_xy[i]
        x1, y1 = pts_xy[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-3:
            continue
        pos = 0.0
        while pos < seg_len:
            limit = (dash_on if drawing else dash_off) - carry
            step = min(limit, seg_len - pos)
            t0 = pos / seg_len
            t1 = (pos + step) / seg_len
            if drawing:
                draw.line(
                    [(x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0), (x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1)],
                    fill=color,
                    width=width,
                )
            pos += step
            carry += step
            if carry >= (dash_on if drawing else dash_off) - 1e-6:
                carry = 0.0
                drawing = not drawing


def _render_axial_panel(
    npz_path: Path,
    panel_w: int,
    panel_h: int,
    label_prefix: str,
    font_title: Any,
    font_sub: Any,
    font_small: Any,
) -> Image.Image:
    """Render one zoomed axial cross-section comparison card."""
    data = np.load(npz_path)
    sl = data["slice_l1"].astype(np.float32)
    gt_l1 = data["gt_l1"].astype(np.float32)
    gap_l1 = data["gap_l1"].astype(np.float32)
    plan_l1 = data["planar_l1"].astype(np.float32)
    grdy_l1 = data["greedy_l1"].astype(np.float32)
    fb_l1 = data["foldbridge_l1"].astype(np.float32)
    meta = json.loads(str(data["meta_json"]))

    header_h = 54
    footer_h = 34
    img_h = panel_h - header_h - footer_h
    img_w = panel_w

    # Robust contrast stretch for grayscale background
    nz = sl[sl > 1.0]
    if meta["mode"] == "m7":
        # Keep m7 crisp on dark obsidian background so colored polylines pop
        norm = np.clip(sl / 255.0, 0.0, 1.0) * 0.78
    else:
        p2, p98 = np.percentile(nz, [2.0, 98.5]) if nz.size > 20 else (0.0, 255.0)
        norm = np.clip((sl - p2) / max(p98 - p2, 1.0), 0.0, 1.0) * 0.88

    # Tight square-aspect bounding box around GT + FoldBridge + partial baseline context
    focus_pts = np.vstack([gt_l1, fb_l1, grdy_l1[: min(len(grdy_l1), len(fb_l1))], plan_l1[: min(len(plan_l1), len(fb_l1))]])
    # Clamp outlier baseline excursions so the papyrus fold itself stays zoomed and readable
    gt_cy, gt_cx = float(np.median(gt_l1[:, 0])), float(np.median(gt_l1[:, 1]))
    gt_span_y = float(np.ptp(gt_l1[:, 0]))
    gt_span_x = float(np.ptp(gt_l1[:, 1]))
    half_win = max(gt_span_y, gt_span_x) * 0.68 + 26.0
    # Center slightly toward centroid of GT + FoldBridge
    cy = 0.65 * gt_cy + 0.35 * float(np.median(focus_pts[:, 0]))
    cx = 0.65 * gt_cx + 0.35 * float(np.median(focus_pts[:, 1]))

    sh, sw = sl.shape
    aspect = float(img_w) / float(img_h)
    half_h = max(36.0, half_win)
    half_w = half_h * aspect

    y0 = int(max(0, math.floor(cy - half_h)))
    y1 = int(min(sh, math.ceil(cy + half_h)))
    x0 = int(max(0, math.floor(cx - half_w)))
    x1 = int(min(sw, math.ceil(cx + half_w)))
    # Re-balance aspect if clipped at edge
    crop_h = max(16, y1 - y0)
    crop_w = max(16, x1 - x0)

    crop_u8 = np.rint(norm[y0:y1, x0:x1] * 255.0).astype(np.uint8)
    rgb_crop = np.stack([crop_u8, crop_u8, crop_u8], axis=-1)
    im_slice = Image.fromarray(rgb_crop, mode="RGB").resize((img_w, img_h), Image.Resampling.BILINEAR)

    sx = float(img_w) / float(crop_w)
    sy = float(img_h) / float(crop_h)

    def _to_px(arr_yx: np.ndarray) -> list[tuple[float, float]]:
        return [((float(p[1]) - x0) * sx, (float(p[0]) - y0) * sy) for p in arr_yx]

    # Semi-transparent yellow highlight band along the severed fold/crack gap
    overlay = Image.new("RGBA", (img_w, img_h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    gap_px = _to_px(gap_l1)
    if len(gap_px) >= 2:
        odraw.line(gap_px, fill=(250, 204, 21, 95), width=max(14, int(round(6.5 * min(sx, sy)))), joint="curve")
    im_slice = Image.alpha_composite(im_slice.convert("RGBA"), overlay).convert("RGB")

    sdraw = ImageDraw.Draw(im_slice)
    # Draw in deliberate z-order: GT (red halo), Planar (orange dashed), Greedy (magenta), FoldBridge3D (cyan bold)
    _draw_polyline(sdraw, _to_px(gt_l1), COL_GT, width=5)
    _draw_polyline(sdraw, _to_px(plan_l1), COL_PLANAR, width=3, dashed=True)
    _draw_polyline(sdraw, _to_px(grdy_l1), COL_GREEDY, width=3)
    _draw_polyline(sdraw, _to_px(fb_l1), COL_FB, width=3)

    # Mark severed left-stub start anchor with crisp bright yellow-white square
    if len(fb_l1) > 0:
        ax, ay = _to_px(fb_l1[:1])[0]
        r_sq = 5
        sdraw.rectangle([ax - r_sq, ay - r_sq, ax + r_sq, ay + r_sq], fill=(254, 240, 138), outline=(15, 23, 42), width=2)

    # Scale bar (500 um) in bottom-right corner
    l1_um = float(meta["voxel_um"]) * 2.0
    bar_l1 = 500.0 / l1_um
    bar_px = int(round(bar_l1 * sx))
    bar_px = max(30, min(bar_px, img_w // 3))
    bx1 = img_w - 14
    bx0 = bx1 - bar_px
    by = img_h - 14
    sdraw.rectangle([bx0 - 7, by - 26, bx1 + 7, by + 6], fill=(15, 23, 42))
    sdraw.line([(bx0, by), (bx1, by)], fill=(255, 255, 255), width=3)
    lbl_sb = "500 um"
    tw, th = _text_size(sdraw, lbl_sb, font_small)
    sdraw.text(((bx0 + bx1 - tw) // 2, by - th - 8), lbl_sb, fill=(255, 255, 255), font=font_small)

    # Assemble card
    card = Image.new("RGB", (panel_w, panel_h), COL_CARD_BG)
    cdraw = ImageDraw.Draw(card)
    card.paste(im_slice, (0, header_h))

    mode_lbl = "surface-m7" if meta["mode"] == "m7" else "Raw CT (zero ML)"
    title_str = f"{label_prefix} {meta['scroll_id']}  ({meta['energy_kev']:.0f} keV, {mode_lbl})"
    sub_str = f"Severed gap: {meta['gap_um']:.0f} um  |  Fold bend: {meta['bend_deg']:.1f} deg"
    cdraw.text((12, 8), title_str, fill=COL_TEXT, font=font_title)
    cdraw.text((12, 31), sub_str, fill=COL_MUTED, font=font_sub)

    foot_str = (
        f"Med err (L0 vx):  Planar {meta['planar_med_vx']:.1f}  |  "
        f"Greedy {meta['greedy_med_vx']:.1f}  |  FoldBridge3D {meta['foldbridge_med_vx']:.2f}"
    )
    cdraw.text((12, header_h + img_h + 9), foot_str, fill=COL_TEXT, font=font_sub)
    cdraw.rectangle([0, 0, panel_w - 1, panel_h - 1], outline=COL_BORDER, width=2)
    return card


def _render_grouped_bar_chart(
    width: int,
    height: int,
    title: str,
    ylabel: str,
    categories: Sequence[str],
    series: Sequence[tuple[str, Sequence[float], tuple[int, int, int]]],
    *,
    y_max: float | None = None,
    value_fmt: str = "{:.1f}",
    font_title: Any,
    font_axis: Any,
    font_val: Any,
) -> Image.Image:
    """Render a publication-clean grouped vertical bar chart with crisp gridlines and value labels."""
    img = Image.new("RGB", (width, height), COL_CARD_BG)
    draw = ImageDraw.Draw(img)

    draw.text((18, 12), title, fill=COL_TEXT, font=font_title)
    draw.text((18, 36), ylabel, fill=COL_MUTED, font=font_axis)

    pad_l, pad_r, pad_t, pad_b = 54, 18, 76, 62
    plot_w = width - pad_l - pad_r
    plot_h = height - pad_t - pad_b
    y_base = pad_t + plot_h

    all_vals = [float(v) for _, vals, _ in series for v in vals]
    vmax = float(y_max) if y_max is not None else max(max(all_vals, default=1.0) * 1.15, 1.0)
    # Round vmax to clean tick ceiling
    if y_max is None:
        step_candidates = [1.0, 2.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 50.0]
        raw_tick = vmax / 4.0
        tick_step = next((s for s in step_candidates if s >= raw_tick), math.ceil(raw_tick / 10.0) * 10.0)
        vmax = tick_step * 4.0
    else:
        tick_step = vmax / 4.0

    # Horizontal gridlines + Y tick labels
    for k in range(5):
        yv = k * tick_step
        yp = int(round(y_base - (yv / vmax) * plot_h))
        draw.line([(pad_l, yp), (width - pad_r, yp)], fill=COL_GRID if k > 0 else COL_MUTED, width=1)
        tlbl = f"{yv:.0f}"
        tw, th = _text_size(draw, tlbl, font_axis)
        draw.text((pad_l - tw - 8, yp - th // 2), tlbl, fill=COL_MUTED, font=font_axis)

    n_cats = len(categories)
    n_ser = len(series)
    group_w = plot_w / max(n_cats, 1)
    bar_gap = 3
    usable_w = group_w * 0.78
    bar_w = max(8, int((usable_w - bar_gap * (n_ser - 1)) / max(n_ser, 1)))

    for ci, cat in enumerate(categories):
        gx_center = pad_l + (ci + 0.5) * group_w
        total_bw = n_ser * bar_w + (n_ser - 1) * bar_gap
        bx_start = gx_center - total_bw * 0.5

        # Subtle highlight divider before final Macro Avg group
        if ci == n_cats - 1 and n_cats > 1:
            sep_x = int(round(pad_l + ci * group_w))
            draw.line([(sep_x, pad_t), (sep_x, y_base)], fill=(148, 163, 184), width=1)

        for si, (_, vals, color) in enumerate(series):
            val = float(vals[ci])
            bh = int(round(min(val, vmax) / vmax * plot_h))
            x0 = int(round(bx_start + si * (bar_w + bar_gap)))
            x1 = x0 + bar_w
            y0 = y_base - bh
            draw.rectangle([x0, y0, x1, y_base], fill=color)
            vlbl = value_fmt.format(val)
            tw, th = _text_size(draw, vlbl, font_val)
            draw.text((int(round((x0 + x1 - tw) * 0.5)), max(pad_t - 18, y0 - th - 4)), vlbl, fill=COL_TEXT, font=font_val)

        # Two-line category label centered below group
        lines = cat.split("\n")
        cur_y = y_base + 7
        for ln in lines:
            tw, th = _text_size(draw, ln, font_axis)
            draw.text((int(round(gx_center - tw * 0.5)), cur_y), ln, fill=COL_TEXT, font=font_axis)
            cur_y += th + 3

    draw.rectangle([0, 0, width - 1, height - 1], outline=COL_BORDER, width=2)
    return img


def render_full_benchmark_figure(
    results_json: Path,
    visual_dir: Path,
    out_png: Path,
    *,
    panel_tags: Sequence[str] = (
        "PHercParis4_78keV_m7",
        "PHerc0139_113keV_m7",
        "PHerc0009B_77keV_m7",
        "PHerc0814_113keV_CT",
    ),
) -> Path:
    """Compose the full 2-row publication figure from verified benchmark JSON and axial overlays."""
    payload = json.loads(results_json.read_text(encoding="utf-8"))
    regimes = payload["regimes"]
    overall = payload["overall_macro"]

    W, H = 2200, 1280
    canvas = Image.new("RGB", (W, H), COL_BG)
    draw = ImageDraw.Draw(canvas)

    f_h1 = _load_font(30, bold=True)
    f_h2 = _load_font(18, bold=False)
    f_leg = _load_font(16, bold=True)
    f_card_title = _load_font(17, bold=True)
    f_card_sub = _load_font(14, bold=False)
    f_small = _load_font(13, bold=True)
    f_chart_title = _load_font(19, bold=True)
    f_axis = _load_font(13, bold=False)
    f_val = _load_font(11, bold=True)

    # Top title & subtitle
    title = "FoldBridge3D v3.1 — Multi-Scroll Public Fold/Crack Severance Benchmark (CPU Only)"
    n_trials = int(payload["protocol"]["total_trials"])
    subtitle = (
        f"{n_trials} blind severed-fold trials (200–400 um gap + mid-Z crack dropout + 800 um distal fold) "
        "across 5 public Herculaneum scrolls & 5 synchrotron energies (53–116 keV)"
    )
    draw.text((34, 22), title, fill=COL_TEXT, font=f_h1)
    draw.text((34, 60), subtitle, fill=COL_MUTED, font=f_h2)

    # Shared Legend Strip
    leg_y = 98
    legend_items = [
        ("Human Ground Truth (.tifxyz)", COL_GT, "line"),
        ("Severed Fold/Crack Gap", COL_GAP, "box"),
        ("Planar Extrapolation", COL_PLANAR, "dashed"),
        ("Naive Greedy Peak-Follower", COL_GREEDY, "line"),
        ("FoldBridge3D v3.1 (Ours)", COL_FB, "line"),
    ]
    cur_x = 34
    for lbl, col, style in legend_items:
        if style == "box":
            draw.rectangle([cur_x, leg_y + 2, cur_x + 24, leg_y + 18], fill=col, outline=COL_MUTED, width=1)
        elif style == "dashed":
            draw.line([(cur_x, leg_y + 10), (cur_x + 10, leg_y + 10)], fill=col, width=4)
            draw.line([(cur_x + 15, leg_y + 10), (cur_x + 25, leg_y + 10)], fill=col, width=4)
        else:
            draw.line([(cur_x, leg_y + 10), (cur_x + 26, leg_y + 10)], fill=col, width=5)
        draw.text((cur_x + 34, leg_y), lbl, fill=COL_TEXT, font=f_leg)
        tw, _ = _text_size(draw, lbl, f_leg)
        cur_x += 34 + tw + 36

    # Row 1: 4 visual axial cross-section panels
    row1_y = 140
    margin_x = 34
    gap_x = 20
    panel_w = (W - 2 * margin_x - 3 * gap_x) // 4
    panel_h = 540

    # Pick available visual files (fallback cleanly to any saved visual if one requested tag wasn't present)
    avail = {p.stem.replace("_visual", ""): p for p in sorted(visual_dir.glob("*_visual.npz"))}
    chosen_tags = [t for t in panel_tags if t in avail]
    for t in avail:
        if len(chosen_tags) >= 4:
            break
        if t not in chosen_tags:
            chosen_tags.append(t)

    prefixes = ("(A)", "(B)", "(C)", "(D)")
    for idx, tag in enumerate(chosen_tags[:4]):
        card = _render_axial_panel(
            avail[tag], panel_w, panel_h, prefixes[idx], f_card_title, f_card_sub, f_small
        )
        canvas.paste(card, (margin_x + idx * (panel_w + gap_x), row1_y))

    # Row 2: 3 quantitative grouped bar charts
    row2_y = row1_y + panel_h + 24
    chart_h = 516
    chart_gap = 22
    chart_w = (W - 2 * margin_x - 2 * chart_gap) // 3

    short_labels = {
        "PHercParis4_78keV_m7": "Paris4\n78keV m7",
        "PHerc0009B_77keV_m7": "0009B\n77keV m7",
        "PHerc0139_113keV_m7": "0139\n113keV m7",
        "PHerc0814_113keV_CT": "0814\n113keV CT",
        "PHerc1667_53keV_CT": "1667\n53keV CT",
        "PHerc0009B_116keV_CT": "0009B\n116keV CT",
    }
    cats = [short_labels.get(r["tag"], r["tag"]) for r in regimes] + ["Macro\nAvg"]

    def _vals(metric: str, overall_key: str) -> tuple[list[float], list[float], list[float]]:
        vp = [float(r["methods"]["planar"][metric]) for r in regimes] + [float(overall["planar"][overall_key])]
        vg = [float(r["methods"]["greedy_peak"][metric]) for r in regimes] + [float(overall["greedy_peak"][overall_key])]
        vf = [float(r["methods"]["foldbridge3d"][metric]) for r in regimes] + [float(overall["foldbridge3d"][overall_key])]
        return vp, vg, vf

    med_p, med_g, med_f = _vals("median_err_l0_vx", "macro_median_err_l0_vx")
    suc_p, suc_g, suc_f = _vals("bridge_success_rate_pct", "macro_bridge_success_rate_pct")
    jmp_p, jmp_g, jmp_f = _vals("sheet_jump_rate_pct", "macro_sheet_jump_rate_pct")

    c1 = _render_grouped_bar_chart(
        chart_w,
        chart_h,
        "(E) Median 3D Surface Recovery Error",
        "L0 voxels (lower is better; ~8–9.6 um/vx)",
        cats,
        [("Planar", med_p, COL_PLANAR), ("Greedy", med_g, COL_GREEDY), ("FoldBridge3D", med_f, COL_FB_BAR)],
        value_fmt="{:.1f}",
        font_title=f_chart_title,
        font_axis=f_axis,
        font_val=f_val,
    )
    c2 = _render_grouped_bar_chart(
        chart_w,
        chart_h,
        "(F) Blind Fold-Bridge Success Rate",
        "% trials <= 5 L0 vx median & distal landing (higher is better)",
        cats,
        [("Planar", suc_p, COL_PLANAR), ("Greedy", suc_g, COL_GREEDY), ("FoldBridge3D", suc_f, COL_FB_BAR)],
        y_max=100.0,
        value_fmt="{:.0f}",
        font_title=f_chart_title,
        font_axis=f_axis,
        font_val=f_val,
    )
    c3 = _render_grouped_bar_chart(
        chart_w,
        chart_h,
        "(G) Cross-Wrap Sheet-Jump Rate (> 8 L0 vx)",
        "% traced vertices jumping onto adjacent wrap (lower is better)",
        cats,
        [("Planar", jmp_p, COL_PLANAR), ("Greedy", jmp_g, COL_GREEDY), ("FoldBridge3D", jmp_f, COL_FB_BAR)],
        y_max=100.0,
        value_fmt="{:.0f}",
        font_title=f_chart_title,
        font_axis=f_axis,
        font_val=f_val,
    )

    canvas.paste(c1, (margin_x, row2_y))
    canvas.paste(c2, (margin_x + chart_w + chart_gap, row2_y))
    canvas.paste(c3, (margin_x + 2 * (chart_w + chart_gap), row2_y))

    # Crisp footer line
    mean_rt = float(overall["foldbridge3d"]["mean_runtime_s"])
    total_si = sum(int(r["mesh_export_quality"]["total_self_intersections"]) for r in regimes)
    med_r_sp = float(np.median([r["mesh_export_quality"]["median_row_spacing_l0_vx"] for r in regimes]))
    med_c_sp = float(np.median([r["mesh_export_quality"]["median_col_spacing_l0_vx"] for r in regimes]))
    footer = (
        f"Public Vesuvius Open Data ONLY (PHercParis4, PHerc0009B, PHerc0139, PHerc0814, PHerc1667)  |  "
        f"Mean CPU bridge time: {mean_rt:.2f} s  |  Exported VC3D spacing: {med_r_sp:.1f} x {med_c_sp:.1f} L0 vx  |  "
        f"Self-intersections: {total_si}  |  Reproduce: python benchmarks/public_multiscroll_benchmark.py"
    )
    draw.text((34, H - 36), footer, fill=COL_MUTED, font=f_card_sub)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png, format="PNG", optimize=True)
    return out_png


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Render FoldBridge3D v3.1 multi-scroll comparison figure.")
    ap.add_argument(
        "--results-json",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "public_multiscroll_v31_results.json",
    )
    ap.add_argument("--visual-dir", type=Path, required=True)
    ap.add_argument(
        "--out-png",
        type=Path,
        default=REPO_ROOT / "docs" / "benchmark_foldbridge_vs_baselines.png",
    )
    args = ap.parse_args(argv)
    out = render_full_benchmark_figure(args.results_json, args.visual_dir, args.out_png)
    print(f"[render_benchmark_figure] Wrote {out} ({out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
