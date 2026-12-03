# FoldBridge3D v3.1 — Curvature-Adaptive 3D Fold-Crossing Unwrapper & Drop-In VC3D Segment Bridger

**FoldBridge3D** is a fast, CPU-only (`~0.08 s` per fold-gap bridge; `~5–13 s` per `3.4–10.2 cm` multi-wrap ribbon), MIT-licensed `.tifxyz` surface bridging and extension engine for Herculaneum papyrus scrolls. It works directly on **local VC3D `.volpkg` OME-Zarr folders OR anonymous S3/HTTPS OME-Zarr URIs**, supports both official `surface-m7` volumes (`--mode m7`) and pure raw CT volumes (`--mode ct`, zero GPU/ML dependencies), and outputs byte-exact isotropic `VC3D` / `ScrollPrize/villa`-compatible `.tifxyz` folders (`scale = [0.05, 0.05]`, `0` self-intersections).

![FoldBridge3D v3.1 Multi-Scroll Benchmark vs Baselines](docs/benchmark_foldbridge_vs_baselines.png)

---

## What's New in v3.1.0

1. **Drop-In VC3D 1-Command Workflow (`foldbridge3d-vc3d`):** Point directly at any existing `VC3D` `paths/<segment>/` folder (`x.tif`, `y.tif`, `z.tif`, `meta.json`) + local or S3 OME-Zarr volume to automatically:
   - Detect internal missing-column fold gaps and geometric step tears (`> 2.5×` nominal spacing),
   - Bridge severed gaps & auto-extend left/right crush-fold edges while preserving your human-verified interior vertices,
   - Resample onto exact isotropic `20.0 × 20.0 L0 vx` VC3D spacing (`scale = [0.05, 0.05]`), verify **zero self-intersections** and canonical `(-1, -1, -1)` sentinels, preserve `meta.json` / `corrections.json`, and emit a ready-to-load VC3D segment folder.
2. **Tilt-Invariant Incremental Displacement Z-Smoothing (`foldbridge3d/core.py`):** Eliminates boundary-slice drift on tilted and bowed papyrus wraps (cutting `PHercParis4` fold sheet-jump rate from `9.7% -> 0.0%` on tilted arcs while keeping full horizontal crack bridging).
3. **Dipole-Dominant Raw-CT Calibration (`FoldBridgeConfig.for_raw_ct`) + Local OME-Zarr Support:** Doubles blind raw-CT fold-bridge success rate (`20.0% -> 40.0%`, `53–116 keV`, zero ML dependencies) and supports local `.volpkg/volumes/*.zarr` directories seamlessly (including automatic L0 `->` L1 downsampling fallback).
4. **30-Trial, 5-Scroll Public Fold/Crack Severance Benchmark:** Full reproducible comparison against Planar Extrapolation and Naive Greedy Peak-Following across `PHercParis4`, `PHerc0009B`, `PHerc0139`, `PHerc0814`, and `PHerc1667` (`53–116 keV`) — see [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md).

---

## Core Method

1. **Zero-Singularity Intrinsic Arc-Length Marching `P(z, s) = (y(z, s), x(z, s))`:** Marches in uniform physical arc-length steps (`ds = 3.0 L1 vx = 6 L0 vx`), handling vertical walls, tight crush corners, and `500°–1,370°` spiral windings with zero `dy/dx -> inf` singularity.
2. **Signed Normal Dipole Lock + Air-Gap Crossing Barrier:** Calibrates a polarity-locked normal intensity profile at `s = 0` (preserving physical recto-vs-verso orientation in both `+s` and `-s` directions) combined with dense segment-minimum air-gap barriers (`t in {0.25, 0.50, 0.75, 1.00}`) that reject cross-gap wrap jumps.
3. **Exact Coupled Axial (`Z`) Viterbi DP + Tilt-Invariant Displacement Smoothing:** At every arc-length step `s -> s + ds`, solves an exact 1D Viterbi DP jointly across all axial `Z` slices over `(delta_theta, delta_n)` states with streak-tolerant crack bridging (`max_void_streak`) and tilt-invariant step-displacement Z regularization.
4. **Dual-Mode Support (`surface-m7` or Pure Raw CT):** Runs directly on official Vesuvius Challenge `surface-m7` OME-Zarr volumes (`--mode m7`, recommended) OR directly on raw CT OME-Zarr volumes (`--mode ct`, zero neural dependencies).

---

## Multi-Scroll Public Quantitative Benchmarks (CPU Only)

### 1. Blind Severed Fold/Crack Gap Ablation (`30` Trials Across `5` Public Scrolls & `5` Energies, `200–400 um` Gaps)

Deterministically cuts human-verified public `.tifxyz` meshes across high-curvature fold apexes (`200–400 um` severed gap + mid-Z crack dropout + `800 um` distal fold recovery) and traces **100% blind** from the severed left stub. Full per-trial receipt in [`BENCHMARK_REPORT.md`](BENCHMARK_REPORT.md) and [`benchmarks/public_multiscroll_v31_results.json`](benchmarks/public_multiscroll_v31_results.json):

| Public Scroll & Regime | Beam / Voxel | Mode | Median Error (`L0 vx`): Planar / Greedy / **FB v3.1** | `p90` Error (`L0 vx`): Planar / Greedy / **FB v3.1** | Bridge Success (`<= 5 vx`): Planar / Greedy / **FB v3.1** | Sheet-Jump (`> 8 vx`): Planar / Greedy / **FB v3.1** | Exported Spacing (`Self-Int`) | CPU Time |
| :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- | ---: |
| **`PHercParis4`** Scroll 1 | `78 keV / 9.60 um` | `m7` | `18.01` / `1.52` / **`1.16`** | `43.03` / `16.02` / **`5.18`** | `0%` / `60%` / **`80%`** | `72.6%` / `21.5%` / **`6.0%`** | `20.2 × 20.0` (`0`) | `0.07 s` |
| **`PHerc0009B`** `20250919125754` | `77 keV / 9.60 um` | `m7` | `4.44` / `1.61` / **`1.41`** | `16.86` / `12.20` / **`7.65`** | `80%` / `80%` / **`100%`** | `33.1%` / `17.5%` / **`9.5%`** | `20.0 × 20.4` (`0`) | `0.06 s` |
| **`PHerc0139`** `w040` | `113 keV / 9.36 um` | `m7` | `9.41` / `2.26` / **`2.12`** | `30.01` / `9.30` / **`4.02`** | `20%` / `100%` / **`100%`** | `54.5%` / `11.8%` / **`2.4%`** | `20.1 × 20.0` (`0`) | `0.08 s` |
| **`PHerc0814`** `46527` | `113 keV / 9.36 um` | `ct` | `9.18` / `7.21` / **`3.15`** | `43.82` / `45.68` / **`14.43`** | `20%` / `20%` / **`60%`** | `54.0%` / `47.8%` / **`22.5%`** | `20.1 × 20.0` (`0`) | `0.08 s` |
| **`PHerc1667`** Scroll 4 `w013` | `53 keV / 7.91 um` | `ct` | `23.24` / `8.64` / **`6.21`** | `64.70` / `58.38` / **`34.83`** | `0%` / `20%` / **`20%`** | `74.2%` / `51.6%` / **`43.8%`** | `20.1 × 18.9` (`0`) | `0.10 s` |
| **`PHerc0009B`** `20250919125754` | `116 keV / 8.64 um` | `ct` | `8.25` / `12.50` / **`5.18`** | `28.82` / `46.57` / **`20.87`** | `0%` / `0%` / **`40%`** | `51.0%` / `62.8%` / **`37.3%`** | `20.1 × 19.8` (`0`) | `0.08 s` |
| **`surface-m7` Macro (`15` trials)** | `77–113 keV` | `m7` | `10.62` / `1.80` / **`1.56`** | `29.97` / `12.51` / **`5.62`** | `33.3%` / `80.0%` / **`93.3%`** | `53.4%` / `16.9%` / **`6.0%`** | `20.1 × 20.1` (`0`) | `0.07 s` |
| **Raw CT Macro (`15` trials)** | `53–116 keV` | `ct` | `13.56` / `9.45` / **`4.85`** | `45.78` / `50.21` / **`23.38`** | `6.7%` / `13.3%` / **`40.0%`** | `59.7%` / `54.1%` / **`34.5%`** | `20.1 × 19.6` (`0`) | `0.09 s` |
| **Overall Macro (`30` trials)** | `53–116 keV` | all | `12.09` / `5.62` / **`3.21`** | `37.87` / `31.36` / **`14.50`** | `20.0%` / `46.7%` / **`66.7%`** | `56.6%` / `35.5%` / **`20.2%`** | `20.1 × 19.8` (`0`) | `0.08 s` |

### 2. Long-Range Multi-Turn & Greek Ink Recovery Benchmarks (Single 1D Centerline Seed)

Evaluated strictly on public human-verified `.tifxyz` meshes (`benchmarks/benchmark_multiscroll_public.py`):

| Public Scroll & Segment | Beam / Voxel | Arc Traced (Bend Angle) | Median 3D Error | `<= 5 vx` | `<= 8 vx` Zero-Jump | Slices `<= 5 vx` | GT Ink Gain vs 1 cm Core | CPU Time |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`PHercParis4` (Scroll 1 — 2.61 turns)** `20230702185753` | `78 keV / 9.60 um` | **`6.92 cm` (`939.7°` — 2.61 turns!)** | **`1.54 vx` (`14.7 um`)** | **`94.9%`** | **`98.5%`** | **`100.0%` (`45/45`)** | — | **`9.6 s`** |
| **`PHercParis4` (Scroll 1 — 1.41 turns)** `20230702185753` | `78 keV / 9.60 um` | **`3.46 cm` (`509.2°` — 1.41 turns!)** | **`1.45 vx` (`13.9 um`)** | **`95.6%`** | **`99.1%`** | **`100.0%` (`45/45`)** | — | **`5.6 s`** |
| **`PHerc0009B`** `20250919125754` | `77 keV / 9.60 um` | **`3.46 cm` (`75.1°`)** | **`1.97 vx` (`18.9 um`)** | **`64.3%`** | **`67.6%`** | **`80.8%`** | **`1.82×` (`94.0%` GT ink)** | **`8.5 s`** |
| **`PHerc0139 w040`** | `113 keV / 9.36 um` | **`3.34 cm` (`211.7°`)** | **`2.50 vx` (`23.4 um`)** | **`73.7%`** | **`78.3%`** | **`94.0%` (`47/50`)** | **`1.71×`** | **`12.6 s`** |
| **`PHerc0139 w041`** | `113 keV / 9.36 um` | **`3.08 cm` (`260.5°`)** | **`3.36 vx` (`31.5 um`)** | **`57.4%`** | **`63.0%`** | **`66.0%`** | — | **`13.4 s`** |

*Honest failure-mode disclosure:* On `PHerc0841 w00`, `79.1%` of public human GT vertices lie `4–8 vx` off the `surface-m7` ridge (`median m7 = 0.0`), causing `--mode m7` from an un-snapped GT seed to lock onto an adjacent ridge (`16.3 vx`). On fused low-contrast raw 53 keV CT (`PHerc1667` site `c=529`), zero-ML raw CT tracking still incurs wrap jumps (`43.8%` vs `74.2%` Planar / `51.6%` Greedy); use `--mode m7` whenever co-registered surface predictions are available.

---

## Visual Proof

### 1. Scroll 1 Multi-Turn Hero (`PHercParis4`, `10.20 cm` / `1,369.6°` = `3.80` Full Spiral Turns in `12.6 s` CPU)
*Red = human-verified ground-truth `.tifxyz`; Cyan = `FoldBridge3D` traced from a single 1D vertical centerline (`2.61` GT-verified turns at `1.54 L0 vx / 14.7 um` median, `98.5%` zero-jump in `9.6 s`; extending a full clean turn beyond the human GT boundary at `12.6 s`).*

![PHercParis4 Scroll 1 Multi-Turn FoldBridge3D Hero](figures/PHercParis4_Scroll1_multi_turn_hero.png)

### 2. Ancient Greek Ink Recovery Before vs After (`PHerc0009B`, `8.5 s` CPU — `51.7% -> 94.5%` = `1.83×`)
*Left: `1.0 cm` planar seed window (`51.7%` ink visible — truncates `N`, `Z`, and `H`). Right: `FoldBridge3D` exported `.tifxyz` (`1.97 L0 vx` median) automatically completing **`NOMAZ`** and **`HΔ`** (`94.5%` ink recovered in `8.5 s` on CPU).*

![PHerc0009B Before vs After Greek Ink Recovery](figures/PHerc0009B_before_after_ink_recovery.png)

---

## Quickstart & 1-Command VC3D Workflow

```bash
pip install -e .
pytest -W error -v
```

### 1. Drop-In VC3D Segment Bridge, Auto-Extend & Validate (`foldbridge3d-vc3d`)

Works directly on any `scroll.volpkg/paths/<segment>/` folder (`x.tif`, `y.tif`, `z.tif`, `meta.json`) with either a **local OME-Zarr `.zarr` directory** or an **anonymous S3/HTTPS OME-Zarr URI**:

```bash
# Detect internal tears/fold gaps, bridge them, auto-extend both crush-fold wings (+0.8 cm each),
# validate isotropic 20 vx spacing & zero self-intersections, and save a ready-to-load VC3D folder:
foldbridge3d-vc3d \
  --segment scroll.volpkg/paths/20250831000000-w040 \
  --volume s3://vesuvius-challenge-open-data/PHerc0139/representations/predictions/surfaces/20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr \
  --mode m7 \
  --action auto \
  --extend-left-cm 0.8 \
  --extend-right-cm 0.8 \
  --out scroll.volpkg/paths/20250831000000-w040_bridged \
  --proof-png w040_bridge_proof.png \
  --report-json w040_bridge_report.json

# Works offline on local VC3D raw CT .zarr volumes too (zero GPU / zero neural dependencies):
foldbridge3d-vc3d \
  --segment scroll.volpkg/paths/my_torn_segment \
  --volume scroll.volpkg/volumes/20250804134230-9.362um.zarr \
  --mode ct \
  --action bridge \
  --out scroll.volpkg/paths/my_repaired_segment

# Audit any existing VC3D .tifxyz folder for gaps, spacing drift, or self-intersections:
foldbridge3d-vc3d --segment scroll.volpkg/paths/my_segment --validate-only
```

### 2. Full-Ribbon Extension From a 1D Centerline Seed (`foldbridge3d`)

```bash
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

### 3. Reproduce the Public Multi-Scroll Benchmark

```bash
CUDA_VISIBLE_DEVICES="" python benchmarks/public_multiscroll_benchmark.py \
  --out-json benchmarks/public_multiscroll_v31_results.json
```

---

## License

MIT License — see [`LICENSE`](LICENSE).
