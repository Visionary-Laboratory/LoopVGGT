# Benchmark datasets

Install datasets separately and pass their common directory as `--data-root`.
The repository contains only scene/frame selection metadata, not images, depth,
meshes, calibration arrays, or model outputs. Dataset licenses and access terms
remain those of their providers.

## Download and prepare

Run these commands from the repository root. The downloader requires Python 3.10+
and `curl`; it needs no model weights, GPU, or extra Python package. Configure
your site's network/proxy settings in the calling shell if necessary.

```bash
# Inspect all sources, archive sizes/checksums, and destinations without downloading.
python scripts/prepare_datasets.py --dataset all \
  --data-root /path/to/benchmarks --download-dir /path/to/dataset-downloads --dry-run

# Download, verify, extract, and check every dataset used by the main table.
python scripts/prepare_datasets.py --dataset all \
  --data-root /path/to/benchmarks --download-dir /path/to/dataset-downloads

# After installing the evaluation dependencies, generate all 377 ETH3D support masks.
python eth3d_support.py --data-root /path/to/benchmarks

# Offline input-coverage check plus checksums of the generated ETH3D masks.
python scripts/prepare_datasets.py --dataset all --data-root /path/to/benchmarks \
  --check-only --eth3d-support-root /path/to/eth3d_recon_support_v2
```

`--dataset` also accepts `hiroom`, `eth3d`, `7scenes`, `scannetpp`, `dtu`,
`dtu64`, `nrgbd`, `dycheck`, `sintel`, or `tum_dynamic`, so interrupted work can
be resumed one dataset at a time. Archive downloads use HTTP/1.1 and resume from
`.part` files. Each retry starts from the current partial-file size, preserving
progress after an interrupted transfer; exhausted retries leave the partial file
for the next invocation. Rerunning verifies the pinned SHA-256 before extracting.
Completed extractions are reused only when their receipt and every member's size match. Failed or
incomplete extractions are repeated. Extraction rejects path traversal, links,
and special files before writing any member. Keep the download directory until
data preparation is complete; it contains archives, integrity receipts, and
DyCheck indexes. Do not run two preparation processes against the same directories.

The six DA3 archives total about 40.9 GB compressed; NRGBD adds 7.8 GB, Sintel
3.4 GB, and TUM 4.5 GB. Allow additional space for the extracted files and
DyCheck. `--dry-run` reports exact archive sizes. `--check-only` performs no
network requests or writes: it checks required frame/depth/calibration/mesh paths,
complete NRGBD RGB/depth/pose counts, and DyCheck metadata coverage. Evaluation
still validates numerical values and calibration. An optional
`--eth3d-support-root` additionally checks all 377 generated mask hashes and
requires exact calibrated-view coverage.

### Archive sources and layout

| Dataset | Public source | Extraction destination under `--data-root` |
|---|---|---|
| HiRoom, ETH3D, 7Scenes, ScanNet++, DTU-49, DTU-64 | [DA3-BENCH at `cb98821d5d4f721704f11bafde0403826b82b638`](https://huggingface.co/datasets/depth-anything/DA3-BENCH/tree/cb98821d5d4f721704f11bafde0403826b82b638), six `<dataset>.zip` files | Root; each ZIP already contains its dataset directory |
| NRGBD | [Official `neural_rgbd_data.zip`](https://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip) | `nrgbd/`; the ZIP starts directly with the nine scene directories |
| Sintel RGB | [Official training images](https://files.is.tue.mpg.de/sintel/MPI-Sintel-training_images.zip) | `sintel/` |
| Sintel depth and cameras | [Official depth training release](https://files.is.tue.mpg.de/jwulff/sintel/MPI-Sintel-depth-training-20150305.zip) | `sintel/` |
| TUM-Dynamic | Eight official Freiburg3 `.tgz` archives from [TUM](https://cvg.cit.tum.de/rgbd/dataset/freiburg3/), as listed in the [MonST3R download script](https://github.com/Junyi42/monst3r/blob/574cc77ad278bad582f470e5382624e01f8769a7/data/download_tum_dynamics.sh) | `tum_dynamic/`; retain each archive's sequence directory |

All archive URLs, byte counts, and SHA-256 values are embedded in
[`scripts/prepare_datasets.py`](../scripts/prepare_datasets.py). DA3 hashes are
upstream Git LFS identifiers at the pinned revision. NRGBD, Sintel, and TUM
hashes were measured from complete official downloads on 2026-11-20; their
servers do not expose dataset revisions. A changed archive fails verification
instead of silently changing the benchmark. Retain the complete archive contents.
NRGBD needs no pose conversion during preparation. Sintel uses the **final**
rendering; the two ZIPs provide the required RGB, depth, and cameras. Optical flow
extras and dynamic-label preprocessing are not used by these evaluators.

Use the preprocessed DA3 archives, following the upstream
[DA3 benchmark instructions](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4/docs/BENCHMARK.md).
Their calibration, masks, and meshes are part of this benchmark; unprocessed
originals can change the protocol. In particular, preserve all ETH3D calibrated
views and their GT depth, including views outside the ten-frame depth task.

### Optional mirrors for slow archive downloads

The following pinned Hugging Face mirrors carry the same archive bytes as
the official releases. Save each archive in the directory passed to
`--download-dir` before running the preparation command. The preparer checks
its size and SHA-256 against the official archive and then extracts it. For
TUM, save the mirrored `.gz` file with its original `.tgz` extension.

| Dataset | Mirror | Archives |
|---|---|---|
| NRGBD | [Aazeus/nrgbd](https://huggingface.co/datasets/Aazeus/nrgbd/tree/23cc4c86358ea3d52b3f609469f5af8b49ae61b3) | `neural_rgbd_data.zip` |
| Sintel | [KevinConnorLee/Sintel](https://huggingface.co/datasets/KevinConnorLee/Sintel/tree/8304a6a05a71c5099eff2c2fb729858c6b018711) | `MPI-Sintel-training_images.zip`, `MPI-Sintel-depth-training-20150305.zip` |
| TUM-Dynamic | [Aazeus/tum-dynamics](https://huggingface.co/datasets/Aazeus/tum-dynamics/tree/cef2bdd737290fa5dba76a95d7ee31e2b0a84346) | The eight `rgbd_dataset_freiburg3_{sitting,walking}_{halfsphere,rpy,static,xyz}` archives |

### DyCheck iPhone data

DyCheck is documented by [KAIR-BAIR/dycheck](https://github.com/KAIR-BAIR/dycheck/blob/ddf77a4e006fdbc5aed28e0859c216da0de5aff5/docs/DATASETS.md),
with its own [download script](https://github.com/KAIR-BAIR/dycheck/blob/ddf77a4e006fdbc5aed28e0859c216da0de5aff5/scripts/download_iphone_dataset.sh).
It is not covered by the Pi3 dataset instructions. The released
[iPhone folder](https://drive.google.com/drive/folders/1cBw3CUKu2sWQfc_1LbFZGbpdQyTFzDEX)
contains the fourteen required sequences.

The preparation script downloads the original, complete `dataset.json`,
`metadata.json`, and `extra.json`, every camera JSON referenced by `dataset.json`,
and **all camera-0 RGB/depth pairs at `extra.json.factor`**. It preserves their
original names and values in `dycheck/<scene>/`. The evaluator subsequently
selects the fixed benchmark frames. Other RGB cameras, other resolutions,
co-visibility masks, and keypoint annotations are not read by this benchmark and
are not downloaded. No scene JSON or pose list is rewritten or reduced.

The script lists the anonymous `embeddedfolderview` indexes; ordinary Drive
folder HTML can show only the first 50 entries. It verifies that every required
frame is present before scheduling the scene's image downloads. Individual files
are validated before atomic publication, recorded with source IDs and SHA-256,
and verified on rerun. These receipts detect local corruption; Drive does not
publish an immutable dataset revision or upstream SHA-256 manifest. The downloader
handles Google's download-confirmation form for the same public file and retries
transient invalid responses. Only validated PNG, NumPy, or JSON payloads are
published. Persistent Google Drive quotas can still require waiting and rerunning
the same command; HTML quota/error responses are never saved as dataset files.

If anonymous Google Drive access is unavailable, the official alternative uses
an authenticated `rclone` Drive remote. After following the official DyCheck
instructions to configure that remote and access the shared release:

```bash
rclone copy --drive-shared-with-me --progress \
  "YOUR_DRIVE_REMOTE:/dycheck-release/datasets/iphone" /path/to/benchmarks/dycheck
python scripts/prepare_datasets.py --dataset dycheck \
  --data-root /path/to/benchmarks --check-only
```

This alternative copies the full upstream iPhone release, including auxiliary
files. Both routes preserve the exact evaluation inputs and layout below.

## Layout

```text
benchmarks/
  hiroom/
    selected_scene_list_val.txt
    data/<scene path>/image/*
    data/<scene path>/depth/<frame>.png
    data/<scene path>/pose/<frame>.npy
    data/<scene path>/aliasing_mask/<frame>.png
    data/<scene path>/cam_K.npy
    fused_pcd/<last-three-scene-components-joined-with-hyphens>.ply
  eth3d/<scene>/
    images/<relative image name>.JPG
    dslr_calibration_jpg/{images,cameras}.txt
    ground_truth_depth/<same relative image name>.JPG
    masks_for_images/<same relative image name>.png
    combined_mesh.ply
  7scenes/7Scenes/
    <scene>/seq-01/frame-000000.{color.png,depth.png,pose.txt}
    stairs/seq-02/frame-000000.{color.png,depth.png,pose.txt}
    meshes/<scene>.ply
  scannetpp/<scene>/
    merge_dslr_iphone/images/iphone/<frame>.jpg
    merge_dslr_iphone/colmap/sparse_render_rgb/{cameras,images,points3D}.bin
    merge_dslr_iphone/render_depth/<frame>.png
    scans/mesh_aligned_0.05.ply
  dtu/{Rectified,Cameras,Points,SampleSet,depth_raw}/...
  dtu64/
    Cameras/00000000_cam.txt
    <scan>/image/00000000.png
  nrgbd/<scene>/
    images/img<number>.png
    depth/depth<number>.png
    poses.txt
  dycheck/<scene>/
    {dataset,metadata,extra}.json
    camera/<frame>.json
    rgb/<factor>x/<frame>.png
    depth/<factor>x/<frame>.npy
  sintel/training/
    final/<scene>/frame_0001.png
    depth/<scene>/frame_0001.dpt
    camdata_left/<scene>/frame_0001.cam
  tum_dynamic/rgbd_dataset_freiburg3_<sequence>/
    {rgb,depth,groundtruth}.txt
    rgb/<timestamp>.png
    depth/<timestamp>.png
```

ETH3D `ground_truth_depth/*.JPG` files contain raw float32 depth, despite their
filename extension. They are not JPEG images. Preserve nested relative image
paths. NRGBD `poses.txt` contains consecutive 4×4 camera-to-world matrices, one
matrix for every RGB/depth pair in numeric filename order. Keep the complete
pose file with complete images; a reduced image set requires the corresponding
reduced pose rows.

## Fixed scene and frame protocol

[`configs/benchmark_frames.json`](../configs/benchmark_frames.json) records the
exact scene order and the input subsets used before sampling. The evaluators
apply these subsets when given complete public archives and reject missing
required frames. Do not replace these names with a new random subset.

| Dataset | Scenes | Inputs used by the released tasks |
|---|---:|---|
| HiRoom | 30 | 400 frames in total; released scene/frame list |
| ETH3D | 11 | 377 calibrated views after known-view exclusions; all for pose/reconstruction, 10 per scene for depth |
| DTU-64 pose | 13 | Mixed released artifact: 727 total frames, with 49 or 64 per scene |
| DTU-49 reconstruction | 22 | 49 views per scan |
| 7Scenes | 7 | `seq-01` first 1000 frames; stairs `seq-02` first 500; 100 per scene for pose/reconstruction, 10 for depth |
| ScanNet++ | 20 | Fixed 100 iPhone frames per scene |
| NRGBD | 9 | Fixed 10 frames per scene |
| DyCheck | 14 | Fixed 10 camera-0 frames per scene |
| Sintel | 14 | Fixed 10 final-render frames per scene |
| TUM-Dynamic | 8 | Ten frames after timestamp association and temporal filtering |

The DA3 task sampler keeps the original input order, shuffles indices using
Python seed 42 when a scene exceeds the frame limit, and restores sorted index
order after selecting. The limit is 100, except DTU-64 (64) and DTU-49 (49).
DTU uses view index 33 as the first/reference view. DTU-64 is the mixed public
artifact; do not expand its 49-view scans to 64 views.

The 10-frame tasks use one NumPy `RandomState(42)` advanced across scenes and
retain its sampled order. NRGBD, DyCheck, and Sintel first use the fixed input
subsets in the metadata, then apply that sampler. ETH3D **depth** retains its
specified `legacy_sorted` protocol: Python seed 42 per scene and sorted selected
indices. Scene filters are applied after sampling, so filtering does not change
which frames a scene receives.

TUM matches RGB/pose and RGB/depth timestamps with a strict 0.02-second tolerance.
It takes every third RGB/pose match, caps at the first 90, drops entries without
a matching depth, then samples ten. Use the four sitting and four walking
Freiburg3 sequences listed in the metadata.

Depth evaluation keeps the original per-model preprocessing and fits one L1
scale and shift per sequence. GT depth cutoffs are 10 m (7Scenes/NRGBD), 80 m
(ETH3D), 3 m (DyCheck), and 70 m (Sintel/TUM). Sintel predictions are also capped
at 70 m after alignment. Aggregation is weighted by valid GT pixels.

## Required ETH3D reconstruction support

Install the **complete** ETH3D depth data for all 377 calibrated benchmark views,
including views outside the 10-frame depth subset. Then run from the repository
root:

```bash
python eth3d_support.py --data-root /path/to/benchmarks
```

This writes `eth3d_recon_support_v2` beside `benchmarks`. For a custom location:

```bash
python eth3d_support.py --data-root /path/to/benchmarks --output /path/to/eth3d-support
python scripts/reproduce.py --model vggt --mode raw \
  --data-root /path/to/benchmarks --eth3d-support-root /path/to/eth3d-support \
  --dataset eth3d --output-dir outputs
```

The mask rule is `isfinite(depth) & (depth > 0) & (occlusion != 1)`. The five
released views without an occlusion PNG use only finite, positive GT depth;
other missing masks are errors. The preparation command validates calibrated
frame coverage and depth dimensions, then writes binary masks with checksums.
Reconstruction verifies every required mask and binds its output directory to
the support manifest identity. Missing or corrupt full support fails explicitly.
Use a fresh output directory if the support changes; previously fused clouds
cannot be reused under a different support identity.
