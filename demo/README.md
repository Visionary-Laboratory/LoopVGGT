# VGGT Demos: DyCheck `backpack` & ETH3D `terrains`

These two bundled demos run the same frozen VGGT-1B twice on the same RGB images: once unlooped (`raw`) and once looped (`loop`), evaluating attention pairs 5 through 8 four times using the [paper's VGGT configuration](../configs/main.json).

From the repository root, activate the [project environment](../docs/installation.md) and run:

```bash
python scripts/download_checkpoints.py --model vggt
python demo/run.py --scene backpack   # DyCheck backpack (10 views, depth)
python demo/run.py --scene terrains   # ETH3D terrains (42 views, 3D reconstruction & pose)
```

The first command downloads and verifies the original [VGGT-1B checkpoint](https://huggingface.co/facebook/VGGT-1B/tree/860abec7937da0a4c03c41d3c269c366e82abdf9) (5.03 GB, public download). If you already have it, pass `--checkpoint /path/to/VGGT-1B.pt`. Both demos run offline once the environment and checkpoint are installed. Use `--output-dir` to choose another destination.

---

## 1. DyCheck `backpack` (10 views, depth)

These ten iPhone views show a person holding a backpack on a set of steps.

| Ten-view depth metric | Raw | Loop |
|---|---:|---:|
| Mean absolute relative error (AbsRel) ↓ | 0.0435 | 0.0218 |
| Fraction within a factor of 1.25 ↑ | 0.9977 | 0.9972 |

Open `outputs/backpack/comparison.gif` to see the RGB and both depth-error maps for every sampled frame, in time order. `comparison.png` shows frame `0_00015`. Dark colors indicate low error, yellow indicates a relative error of at least 10%, and grey marks pixels without valid depth. `metrics.json` contains the sequence scores computed before color clipping.

### Sample and scoring

The [frame list](backpack/frames.json) preserves the benchmark input order. The sample includes the original camera-0 RGB frames at 2× downsampling and their corresponding LiDAR depth arrays, losslessly compressed into `backpack/depth.npz` and keyed by frame ID. VGGT receives the RGB images only. The evaluator matches the center crop, uses valid reference depths below 3 m, and fits one scale and shift per ten-frame prediction using the same code as the main evaluation.

The sample is from the **DyCheck iPhone dataset**, released with Hang Gao et al., *Monocular Dynamic View Synthesis: A Reality Check*, NeurIPS 2022. Please credit the dataset authors when using the sample. [Project page](https://hangg7.com/dycheck/) · [Official dataset and download instructions](https://github.com/KAIR-BAIR/dycheck/blob/main/docs/DATASETS.md)

---

## 2. ETH3D `terrains` (42 views, 3D reconstruction & camera pose)

These 42 indoor corridor DSLR views evaluate unposed multi-view camera pose estimation and 3D point-cloud reconstruction.

| 42-view pose & 3D reconstruction metric (filename order) | Raw | Loop |
|---|---:|---:|
| Camera pose AUC@3° (%) ↑ | 10.34 | 12.81 |
| Camera pose AUC@30° (%) ↑ | 81.35 | 84.94 |
| Overall 3D distance (m) ↓ | ~0.326 | ~0.288 |
| Accuracy / Completeness (m) ↓ | ~0.429 / ~0.222 | ~0.367 / ~0.209 |

Open `outputs/terrains/comparison.png` to inspect the side-by-side 7.61M-point 3D RGB point cloud comparison (`DSC_0614` wall relief on top, `DSC_0658` corridor on bottom), rendered from identical raw-canonical cameras after whole-scene Sim(3) alignment without confidence filtering. `outputs/terrains/raw.ply` and `outputs/terrains/loop.ply` save the aligned TSDF-fused 3D point clouds (100,000 points each, in metric ground-truth coordinates) for interactive inspection in Open3D, MeshLab, or CloudCompare. `metrics.json` records all pose and reconstruction scores. (Small run-to-run variation of ~0.1–0.2 points in 3D reconstruction metrics is expected because Open3D samples mesh points without a fixed seed, as noted in [docs/paper_metrics.md](../docs/paper_metrics.md).)

### Sample and scoring

The [frame list](terrains/frames.json) uses sequential filename order (`DSC_0614`–`DSC_0671`), matching `scripts/demo.py`'s default directory order. (The main-table benchmark protocol in `configs/benchmark_frames.json` uses COLMAP `images.txt` order, where VGGT's `terrains` AUC@30° improves from `62.96% → 77.58%` and full-resolution TSDF F1 improves from `66.06% → 76.83%`.) To keep the repository compact (~11 MB vs. 345 MB raw DSLR JPEGs), `terrains/rgb/` stores the 42 images pre-resized with `load_and_preprocess_images(..., mode="crop")` to VGGT's exact `518×350` input resolution as lossless PNGs, so VGGT receives the exact same input tensor as the original DSLR images. `terrains/gt.npz` bundles the 42 ground-truth camera extrinsics, the ETH3D ground-truth mesh (`combined_mesh.ply`), and the visibility masks downsampled to `518×350`.

The sample is from the **ETH3D Multi-View Stereo Benchmark**, released with Thomas Schöps et al., *A Multi-View Stereo Benchmark with High-Resolution Images and Multi-Camera Videos*, CVPR 2017 (CC BY-NC-SA 4.0). Please credit the dataset authors when using the sample. [ETH3D benchmark](https://www.eth3d.net/)
