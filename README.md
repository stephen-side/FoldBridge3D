# FoldBridge3D v3.0 — Curvature-Adaptive 3D Dipole-Locked Coupled Viterbi Fold-Crossing Unwrapper

**FoldBridge3D** is a fast, CPU-only (`~5–13s` per `3.4 cm` multi-wrap ribbon), MIT-licensed `.tifxyz` surface extension engine for Herculaneum papyrus scrolls. Starting from a single 1D vertical centerline of any seed `.tifxyz` patch, FoldBridge3D marches bidirectionally in physical arc-length around high-curvature crush folds and full `360°+` spiral loops without height-field singularities (`dy/dx -> inf`) and outputs standard `VC3D` / `ScrollPrize/villa`-compatible `.tifxyz` surfaces (`scale = (0.05, 0.05)`).

## Core Method

1. **Zero-Singularity Intrinsic Arc-Length Marching `P(z, s) = (y(z, s), x(z, s))`:** Marches in uniform physical arc-length steps (`ds = 3.0 L1 vx = 6 L0 vx`), handling vertical walls, `90°` crush corners, and `500°+` spiral windings smoothly.
2. **Signed Normal Dipole Lock + Air-Gap Crossing Barrier:** Calibrates a polarity-locked normal intensity profile at `s = 0` (preserving physical recto-vs-verso orientation in both `+s` and `-s` directions) combined with dense segment-minimum air-gap barriers (`t in {0.25, 0.50, 0.75, 1.00}`) that reject cross-gap wrap jumps.
3. **Exact Coupled Axial (`Z`) Viterbi Dynamic Programming:** At every arc-length step `s -> s + ds`, solves an exact 1D Viterbi DP jointly across all axial `Z` slices over `(delta_theta, delta_n)` states, plus streak-tolerant crack bridging (`max_void_streak`) so local cracks and dashed `surface-m7` gaps are crossed cleanly without tearing.
4. **Dual-Mode Support (`surface-m7` or Pure Raw CT):** Runs directly on official Vesuvius Challenge `surface-m7` OME-Zarr volumes (`--mode m7`, recommended) OR directly on raw CT OME-Zarr volumes (`--mode ct`, zero neural dependencies).

## Multi-Scroll Public Quantitative Benchmarks (CPU Only, Single 1D Centerline Seed)

Evaluated strictly on **public, human-verified Vesuvius Challenge `.tifxyz` ground-truth segments** spanning `77 keV`, `78 keV`, and `113 keV` scans (zero training on test scrolls; zero GP-27 overlap; evaluated against unclipped `5×`-densified 3D ground-truth meshes):

| Public Scroll & Segment | Beam / Voxel | Arc Traced (Bend Angle) | Median 3D Error | `<= 5 vx` | `<= 8 vx` Zero-Jump | Slices `<= 5 vx` | GT Ink Gain vs 1 cm Core | CPU Time |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PHercParis4` (Scroll 1 — 2.61 turns)** `20230702185753` | `78 keV / 9.60 um` | **`6.92 cm` (`939.7°` — 2.61 turns!)** | **`1.54 vx` (`14.7 um`)** | **`94.9%`** | **`98.5%`** | **`100.0%` (`45/45`)** | — | **`9.6 s`** |
| **`PHercParis4` (Scroll 1 — 1.41 turns)** `20230702185753` | `78 keV / 9.60 um` | **`3.46 cm` (`509.2°` — 1.41 turns!)** | **`1.45 vx` (`13.9 um`)** | **`95.6%`** | **`99.1%`** | **`100.0%` (`45/45`)** | — | **`5.6 s`** |
| **`PHerc0009B`** `20250919125754` | `77 keV / 9.60 um` | **`3.46 cm` (`75.1°`)** | **`1.97 vx` (`18.9 um`)** | **`64.3%`** | **`67.6%`** | **`80.8%`** | **`1.82×` (`94.0%` GT ink)** | **`8.5 s`** |
| **`PHerc0139 w040`** | `113 keV / 9.36 um` | **`3.34 cm` (`211.7°`)** | **`2.50 vx` (`23.4 um`)** | **`73.7%`** | **`78.3%`** | **`94.0%` (`47/50`)** | **`1.71×`** | **`12.6 s`** |
| **`PHerc0139 w041`** | `113 keV / 9.36 um` | **`3.08 cm` (`260.5°`)** | **`3.36 vx` (`31.5 um`)** | **`57.4%`** | **`63.0%`** | **`66.0%`** | — | **`13.4 s`** |

*Honest failure-mode disclosure:* On `PHerc0841 w00`, direct inspection showed the public human `.tifxyz` mesh has `median surface-m7 = 0.0` (`79.1%` of GT vertices lie off the `m7` ridge by `4–8` voxels), causing `--mode m7` from an un-snapped GT seed to lock onto an adjacent ridge (`16.3 vx`). When GT and `surface-m7` are co-registered (as on `PHercParis4`, `PHerc0009B`, and `PHerc0139`), FoldBridge3D achieves `1.45–3.36 L0 vx` (`14–32 um`) median accuracy across `75°–509°` curves in `5–13 s` on CPU.

### Visual Proof

#### 1. Scroll 1 Multi-Turn Hero (`PHercParis4`, `10.20 cm` / `1,369.6°` = `3.80` Full Spiral Turns in `12.6s` CPU)
*Red = human-verified ground-truth `.tifxyz`; Cyan = `FoldBridge3D v3.0` traced from a single 1D vertical centerline (`2.61` GT-verified turns at `1.54 L0 vx / 14.7 um` median, `98.5%` zero-jump in `9.6s`; extending a full clean turn beyond the human GT mesh boundary at `12.6s`).*

![PHercParis4 Scroll 1 Multi-Turn FoldBridge3D Hero](figures/PHercParis4_Scroll1_multi_turn_hero.png)

#### 2. Ancient Greek Ink Recovery Before vs After (`PHerc0009B`, `8.5s` CPU — `51.7% -> 94.5%` = `1.83×`)
*Left: `1.0 cm` planar seed window (`51.7%` ink visible — truncates `N`, `Z`, and `H`). Right: `FoldBridge3D v3.0` exported `.tifxyz` (`<= 10 L0 vx` accuracy, `1.97 L0 vx` median) automatically completing **`NOMAZ`** and **`HΔ`** (`94.5%` ink recovered in `8.5s` on CPU).*

![PHerc0009B Before vs After Greek Ink Recovery](figures/PHerc0009B_before_after_ink_recovery.png)

#### 3. Additional Multi-Scroll Proofs (`PHerc0139 w040`, `PHerc0139 w041`, `PHerc0009B`)
- `figures/PHercParis4_Scroll1_78keV_gt_red_vs_foldbridge_cyan.png` (`509.2°` / `1.41` turns, `1.45 L0 vx` median, `99.1%` zero-jump, `5.6s` CPU)
- `figures/PHerc0009B_77keV_gt_red_vs_foldbridge_cyan.png` (`77 keV`, `1.97 L0 vx` median, `8.5s` CPU)
- `figures/PHerc0139_w040_gt_red_vs_foldbridge_cyan.png` (`113 keV`, `211.7°`, `2.50 L0 vx` median, `94.0%` slices `<= 5 vx`, `12.6s` CPU)
- `figures/PHerc0139_w041_gt_red_vs_foldbridge_cyan.png` (`113 keV`, `260.5°`, `3.36 L0 vx` median, `13.4s` CPU)

## Quickstart

```bash
pip install -e .
pytest -W error

# Extend any VC3D / villa .tifxyz seed patch across crush folds (CPU only, ~5-15s):
foldbridge3d \
  --seed path/to/seed_patch.tifxyz \
  --volume s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \
  --mode m7 \
  --voxel-um 9.362 \
  --extend-left-cm 1.7 \
  --extend-right-cm 1.7 \
  --out extended_wide.tifxyz \
  --proof-png fold_proof.png
```

## License

MIT License — see `LICENSE`.
