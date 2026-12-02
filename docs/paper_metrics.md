# Paper reference values

These are the printed values in Tables 1–6 of *Training-Free Looped Vision
Geometry Transformers*, for the configurations in `configs/main.json`.
They are comparison targets, not generated evaluation outputs. No per-scene
results are distributed. The manuscript PDF used for transcription has SHA-256
`356861e1031ea24099b565b1a1bbfd61c73f55a372f5693607a16ef92d34eb05`.

After completing the full raw and loop runs:

```bash
python scripts/compare_paper.py --output-dir results --output results/paper_comparison.csv
```

The comparison checks all 360 per-benchmark values and 28 aggregate values.
A match means the measured value rounds to the printed value at its printed
precision. The report retains unrounded measurements and signed differences;
missing values and differences cause a nonzero exit status. This is an exact
printed-value comparison, not an automatic verdict on practical reproducibility.
Small last-digit differences can arise from numerical variation and stochastic
evaluation: the pinned upstream reconstruction evaluator samples mesh points
with Open3D without setting its random seed, so identical predictions can produce
slightly different reconstruction scores. Report the measured values and
differences when assessing such cases; do not replace them with paper values.
Missing results and materially larger discrepancies still require investigation.
For diagnostics on a partial run, add `--allow-incomplete`; missing cells still
fail the comparison. Use `--model MODEL` to check one model.

Camera AUC, F1 and depth accuracy use percent. Reconstruction distances use cm
on HiRoom, mm on DTU, and metres on ETH3D/7Scenes/ScanNet++. AbsRel is unscaled.
DTU F1 and unsupported VGGT-Ω tasks are absent, not zero. VGGT-Ω uses its own
10-frame ETH3D/7Scenes pose protocol; the other models use their main protocol.

Table 1 averages loop-minus-raw differences over supported benchmarks for AUC,
F1 and depth accuracy. Distance and AbsRel use the mean of each benchmark's
relative reduction, `100 × (raw − loop) / raw`. These aggregates must be computed
from unrounded generated values, not from the rounded entries below.

Pi3 reconstruction on ETH3D, 7Scenes and ScanNet++ samples the ground-truth
mesh using the face allocation of the original Pi3 evaluation environment
([Open3D 0.16](https://github.com/isl-org/Open3D/blob/v0.16.0/cpp/open3d/geometry/TriangleMesh.cpp)).
It allocates a rounded cumulative number of samples by triangle area and draws
uniform positions within each triangle. Open3D 0.19 instead draws a triangle
independently for each sample. The evaluator implements the earlier allocation
inside the shared environment. Positions within each face remain random, so
the final distances and F1 can vary between runs.

## Table 1: Shared configurations: aggregate changes

| Model | ΔAUC@3 | ΔAUC@30 | ΔF1 | Distance reduction (%) | Δδ1.25 | AbsRel reduction (%) |
| --- | --- | --- | --- | --- | --- | --- |
| VGGT | 0.762 | 0.127 | 2.283 | 2.56 | 0.226 | 1.85 |
| Pi3 | 0.206 | 0.182 | 0.334 | 2.01 | 0.088 | 1.35 |
| DA3 | 0.319 | 0.113 | 0.263 | 0.54 | 0.059 | 0.06 |
| MapAnything | 1.322 | 0.590 | 2.217 | 3.49 | -0.060 | 1.18 |
| VGGT-Ω | 0.336 | 0.152 | — | — | 0.094 | 0.49 |

## Table 2: Static-scene camera pose

| Model | Mode | HiRoom AUC@3 | HiRoom AUC@30 | ETH3D AUC@3 | ETH3D AUC@30 | DTU AUC@3 | DTU AUC@30 | 7Scenes AUC@3 | 7Scenes AUC@30 | ScanNet++ AUC@3 | ScanNet++ AUC@30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGGT | raw | 48.19 | 88.02 | 29.42 | 81.68 | 79.66 | 85.26 | 23.11 | 84.73 | 59.55 | 94.37 |
| VGGT | loop | 52.20 | 89.54 | 29.19 | 82.87 | 79.85 | 85.33 | 23.09 | 84.77 | 60.29 | 94.54 |
| Pi3 | raw | 66.80 | 94.78 | 31.95 | 85.11 | 62.36 | 94.79 | 25.52 | 85.93 | 54.11 | 93.49 |
| Pi3 | loop | 66.94 | 94.79 | 32.22 | 85.80 | 62.42 | 94.90 | 26.26 | 86.06 | 54.15 | 93.80 |
| DA3 | raw | 80.15 | 95.90 | 48.46 | 91.41 | 93.99 | 99.38 | 27.50 | 86.69 | 84.66 | 98.27 |
| DA3 | loop | 80.20 | 95.90 | 48.54 | 91.68 | 94.21 | 99.40 | 27.51 | 86.69 | 84.77 | 98.27 |
| MapAnything | raw | 30.51 | 87.88 | 24.05 | 82.65 | 10.37 | 81.96 | 16.89 | 82.58 | 26.56 | 89.66 |
| MapAnything | loop | 33.50 | 89.01 | 29.87 | 85.08 | 10.33 | 81.85 | 17.97 | 82.71 | 28.86 | 90.13 |
| VGGT-Ω | raw | — | — | 44.18 | 91.44 | — | — | 54.81 | 94.25 | — | — |
| VGGT-Ω | loop | — | — | 44.04 | 91.51 | — | — | 55.87 | 94.39 | — | — |

## Table 3: NRGBD and dynamic-scene camera pose

| Model | Mode | NRGBD AUC@3 | NRGBD AUC@30 | DyCheck AUC@3 | DyCheck AUC@30 | Sintel AUC@3 | Sintel AUC@30 | TUM-Dynamic AUC@3 | TUM-Dynamic AUC@30 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGGT | raw | 70.04 | 95.90 | 21.16 | 77.43 | 18.36 | 66.06 | 24.81 | 75.38 |
| VGGT | loop | 70.04 | 95.97 | 22.33 | 76.73 | 18.99 | 64.03 | 25.19 | 76.21 |
| Pi3 | raw | 76.38 | 96.96 | 27.72 | 81.01 | 16.93 | 59.34 | 20.65 | 67.43 |
| Pi3 | loop | 75.88 | 97.05 | 28.89 | 81.58 | 16.40 | 59.20 | 21.11 | 67.29 |
| DA3 | raw | 93.50 | 99.19 | 50.63 | 89.83 | 21.75 | 62.27 | 27.04 | 68.56 |
| DA3 | loop | 93.99 | 99.27 | 51.16 | 90.01 | 22.86 | 62.70 | 27.31 | 68.58 |
| MapAnything | raw | 35.14 | 87.13 | 4.71 | 61.85 | 6.67 | 38.01 | 6.39 | 47.17 |
| MapAnything | loop | 33.99 | 87.43 | 4.76 | 62.04 | 7.14 | 38.00 | 6.76 | 47.95 |
| VGGT-Ω | raw | 87.49 | 98.12 | 52.12 | 91.07 | 51.59 | 87.58 | 40.56 | 85.93 |
| VGGT-Ω | loop | 88.15 | 98.21 | 52.91 | 91.28 | 51.69 | 88.06 | 40.09 | 85.86 |

## Table 4: Unposed reconstruction

| Model | Mode | HiRoom F1 | HiRoom Distance | ETH3D F1 | ETH3D Distance | DTU F1 | DTU Distance | 7Scenes F1 | 7Scenes Distance | ScanNet++ F1 | ScanNet++ Distance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| VGGT | raw | 53.79 | 10.33 | 62.86 | 0.5748 | — | 1.9405 | 48.16 | 0.1401 | 67.40 | 0.0791 |
| VGGT | loop | 60.43 | 8.88 | 64.52 | 0.5759 | — | 1.9414 | 48.12 | 0.1425 | 68.27 | 0.0785 |
| Pi3 | raw | 80.41 | 3.69 | 73.41 | 0.4483 | — | 2.9933 | 51.80 | 0.0869 | 65.75 | 0.0701 |
| Pi3 | loop | 81.70 | 3.68 | 71.36 | 0.4538 | — | 2.7703 | 53.19 | 0.0842 | 66.46 | 0.0698 |
| DA3 | raw | 85.20 | 4.63 | 79.60 | 0.4456 | — | 1.7832 | 50.55 | 0.1229 | 78.33 | 0.0675 |
| DA3 | loop | 86.46 | 4.60 | 78.51 | 0.4436 | — | 1.7646 | 51.49 | 0.1220 | 78.27 | 0.0675 |
| MapAnything | raw | 45.01 | 8.48 | 57.76 | 0.5929 | — | 7.4345 | 52.67 | 0.0982 | 36.43 | 0.1110 |
| MapAnything | loop | 45.99 | 8.11 | 61.13 | 0.5915 | — | 6.8887 | 55.88 | 0.0947 | 37.74 | 0.1088 |

## Table 5: Static video depth

| Model | Mode | ETH3D δ1.25 | ETH3D AbsRel | 7Scenes δ1.25 | 7Scenes AbsRel | NRGBD δ1.25 | NRGBD AbsRel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VGGT | raw | 98.35 | 0.0385 | 92.71 | 0.0656 | 98.96 | 0.0155 |
| VGGT | loop | 98.40 | 0.0370 | 92.76 | 0.0656 | 98.97 | 0.0156 |
| Pi3 | raw | 99.68 | 0.0272 | 93.59 | 0.0629 | 98.97 | 0.0132 |
| Pi3 | loop | 99.71 | 0.0262 | 93.62 | 0.0626 | 98.88 | 0.0137 |
| DA3 | raw | 99.50 | 0.0217 | 93.48 | 0.0610 | 99.15 | 0.0090 |
| DA3 | loop | 99.49 | 0.0218 | 93.48 | 0.0610 | 99.15 | 0.0089 |
| MapAnything | raw | 98.32 | 0.0353 | 93.78 | 0.0694 | 98.75 | 0.0289 |
| MapAnything | loop | 98.48 | 0.0348 | 93.80 | 0.0690 | 98.77 | 0.0291 |
| VGGT-Ω | raw | 99.91 | 0.0138 | 94.65 | 0.0539 | 99.67 | 0.0098 |
| VGGT-Ω | loop | 99.91 | 0.0138 | 94.63 | 0.0538 | 99.67 | 0.0098 |

## Table 6: Dynamic video depth

| Model | Mode | DyCheck δ1.25 | DyCheck AbsRel | Sintel δ1.25 | Sintel AbsRel | TUM-Dynamic δ1.25 | TUM-Dynamic AbsRel |
| --- | --- | --- | --- | --- | --- | --- | --- |
| VGGT | raw | 93.41 | 0.0640 | 62.86 | 0.2808 | 92.84 | 0.0803 |
| VGGT | loop | 94.65 | 0.0601 | 62.84 | 0.2715 | 92.87 | 0.0813 |
| Pi3 | raw | 97.34 | 0.0475 | 68.88 | 0.5116 | 96.70 | 0.0474 |
| Pi3 | loop | 97.50 | 0.0463 | 69.26 | 0.4936 | 96.70 | 0.0467 |
| DA3 | raw | 95.71 | 0.0536 | 67.01 | 0.2591 | 94.49 | 0.0830 |
| DA3 | loop | 95.73 | 0.0536 | 67.34 | 0.2585 | 94.50 | 0.0828 |
| MapAnything | raw | 93.91 | 0.0773 | 61.36 | 0.4286 | 94.40 | 0.0930 |
| MapAnything | loop | 93.33 | 0.0776 | 61.36 | 0.4086 | 94.43 | 0.0917 |
| VGGT-Ω | raw | 98.60 | 0.0279 | 92.36 | 0.0831 | 97.39 | 0.0350 |
| VGGT-Ω | loop | 98.60 | 0.0278 | 92.91 | 0.0815 | 97.41 | 0.0350 |

