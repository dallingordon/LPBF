# LPBF thermal history surrogate

Goal: a fast learned surrogate that predicts the temperature history (and from it, hardness)
of points inside a part printed by laser powder bed fusion (LPBF), fast enough for real-time use.

Baseline: Schüßler, Schulze, Dietrich (KIT), *Towards real-time prediction of thermal history and
hardness in LPBF using deep learning*, Computational Materials Science 274 (2026) 115025,
doi:[10.1016/j.commatsci.2026.115025](https://doi.org/10.1016/j.commatsci.2026.115025).
Their LSTM (model B) reaches 2.6 K RMSE at ~0.045 s per point. The plan here is to benchmark
hierarchical (multi-rate) Mamba models against it.

## Dataset

- KIT RADAR, doi:[10.35097/pmem1cb9gu1ck8xz](https://doi.org/10.35097/pmem1cb9gu1ck8xz),
  license **CC BY-NC-ND 4.0**. 307 GB in two zips. Data is not stored in this repo.
- Source: Abaqus multiscale FE model of AISI 4140 (42CrMo4). Machine: SLM280, 80 µm spot,
  30 µm layers, bidirectional hatch.
- We have the **Testing zip** only (62 GB, unzipped to 64 GB), on BU SCC at
  `/projectnb/nsf-energize/dgordon/Projects/LPBF/data`.
- The Testing zip holds only the paper's **generalization sets** (Tables 4 and 5), not the 36
  nominal configurations:
  - base plate temperature: BPT Minus10 / Minus20 / Plus10 / Plus20
  - Power, Speed, Rot, Rot_BPT, Rot_Power ±10/20, Rot_Speed
  - unseen geometries: Rot_Geo5x5, Rot_Geo5x10, Rot_GeoD5
- **194 builds, 167,888 `.h5` files.** Points per build: 79 × 432, 79 × 1088, 9 × 720,
  9 × 864, 9 × 1520, 9 × 2208.

Layout:

```
data/V14_FEMData__Testing/<test category>/<sim folder = one build>/sequence_XXXX.h5
```

### One file = one point under one layer's scan

Each `.h5` holds a single dataset `data` of shape **(20000, 25)**: 20,000 time steps at a
fixed 2e-4 s (4 s total) for one evaluation point.

| # | Column | Unit |
|---|---|---|
| 0 | step index | - |
| 1 | total frame | - |
| 2 | step frame | - |
| 3 | total time | s |
| 4 | step time | s |
| 5 | export interval | s |
| 6 | step percentage = % progress of the laser spot along the current scan vector | % |
| 7 | laser spot diameter | mm |
| 8 | laser power (0 = off) | W |
| 9 | laser speed | mm/s |
| 10-12 | scan vector start x, y, z | mm |
| 13-15 | scan vector end x, y, z | mm |
| 16-18 | evaluation point x, y, z (constant) | mm |
| 19 | hatch angle | deg |
| 20 | **temperature** | K |
| 21 | austenite fraction | - |
| 22 | martensite fraction | - |
| 23 | Hollomon-Jaffe parameter P_HJ | - |
| 24 | Vickers hardness | HV |

Laser spot position = start + (col 6 / 100) × (end − start). This was checked on real data:
the fit is 0.999 consistent along each vector.

What a sequence actually is (checked on Sim0052, `sequence_0000`):
- **One layer only:** a single scan-vector height (z = 1.56 mm, the top layer), a single hatch
  angle (36°), and about 90 scan vectors. There are no time gaps.
- The laser scans that layer for about 0.6 s. The remaining ~3.4 s is cooling.
- The point sits 0 to 0.3 mm below that layer, so it sees the heat from the layer above it.

So a file is **not** the whole build history at a point. It is how one point heats and cools
while the top layer is scanned.

A **build** (sim folder) is one simulated print. Its points form a dense block of about
1 × 1 × 0.3 mm (about 10 layers deep) near the center of the part. In Sim0052 the part is about
6 × 6 mm with its top layer at z = 1.56 mm. Split train/val/test **by build** to avoid leakage
between neighboring points.

## Task

Predict T(t) step by step (autoregressively) from the laser state and the point's position.
Hardness then follows from the predicted T(t) via the non-isothermal Hollomon-Jaffe model.

Paper's 12 model inputs: P, laser on/off, v, sin(α), cos(α), Δx₀, Δy₀, Δz₀ (laser-to-point, in the
scan-vector frame), Δz_BP (height above plate), Δt_cooling, BPT, T(t−1). Target: T(t).

Paper's results (Table 2, test split, mean ± std):

| Model | Layers × units | Params | RMSE (K) | ΔT_max (K) | ΔT_end (K) | ΔHV (HV1) |
|---|---|---|---|---|---|---|
| A | 1 × 16 | 1,937 | 4.3 ± 1.9 | 55 ± 108 | 4.2 ± 3.2 | 10 ± 28 |
| **B** | 2 × 32 | 14,369 | **2.6 ± 1.2** | 25 ± 48 | 2.3 ± 2.1 | 5 ± 16 |
| C | 4 × 64 | 119,873 | 4.8 ± 2.4 | 24 ± 44 | 6.8 ± 4.3 | 6 ± 19 |

Generalization (Tables 4 and 5): unseen hatch angles and BPT 2.0 to 2.3 K, unseen power
8.6 ± 5.4 K, unseen speed 11.9 ± 6.4 K, Ø5 cylinder 4.0 ± 1.1 K. Inference is ~0.045 s per point
(ensemble, batch 256, RTX 4090).

The Testing zip has no nominal configurations, so the in-distribution 2.6 K number can't be
reproduced without the 245 GB training zip. The Table 4/5 sets can be compared directly.

## Figures

**One point's history** (Sim0052, `sequence_0000`, point at z = 1.25 mm, 0.31 mm below the
scanned layer). Orange = laser on. The temperature climbs as the tracks come closer, peaks
around 660 K when the laser passes overhead, then cools for the remaining ~3.4 s. Layer height
and hatch angle stay constant through the whole record. Hardness drops slightly (≈604 → 598 HV)
from tempering.

![one point](figures/point.png)

**Whole part** (`--full`). Grey box = part outline. Cyan = current scan vector plus a fading trail
of the last 20, showing the hatch pattern. Green dot = laser spot. Colored dots = the
evaluation-point block, colored by temperature.

![whole part](figures/build_full.gif)

**Evaluation-point block only** (default view, zoomed to the points).

![point block](figures/build.gif)

### Regenerating the figures (on SCC)

```bash
cd /projectnb/nsf-energize/dgordon/Projects/LPBF && module load python3
SIM="$(ls -d data/*/*/*Sim0052* | head -1)"
python scripts/inspect_point.py "$(ls $SIM/sequence_*.h5 | head -1)" point.png
python scripts/build_gif.py "$SIM" build_full.gif 150 --full
python scripts/build_gif.py "$SIM" build.gif 150
python scripts/data_stats.py data/ 500      # column ranges and per-category counts
```

## Repo layout

- `scripts/build_gif.py`: animate one build (points colored by T, laser track and spot)
- `scripts/inspect_point.py`: multi-panel plot and text summary for one point
- `scripts/data_stats.py`: dataset-wide stats on a random sample of files
- `scripts/laser.py`: shared helpers (scan-vector segments, laser spot position)
- `notes/`: dated working notes (SCC setup, download, findings)
- `figures/`: figures used in this README
