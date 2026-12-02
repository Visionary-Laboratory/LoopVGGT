# Installation

All five models use **one environment**: Linux, Python 3.12, PyTorch 2.4.0 with
CUDA 12.1, torchvision 0.19.0, xFormers 0.0.27.post2 and NumPy 1.26.4. GPU runs
require a compatible NVIDIA driver and bfloat16 support. VRAM requirements vary
with the model, image count and resolution; full benchmarks are substantially
larger than a two-image inference example.

From the repository root, create and activate a fresh environment:

```bash
conda env create -f environment.yml
conda activate loopvggt
python scripts/setup_dependencies.py
python scripts/check_environment.py
```

The last command checks library versions, source revisions, the evaluator patch,
all model imports, `pip check`, and CUDA availability. It does not load weights or
run inference. On a host used only for preparing dependencies, use:

```bash
python scripts/check_environment.py --cpu-only
```

A Python 3.12 venv is also supported:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_dependencies.py
python scripts/check_environment.py
```

## Fresh installation with uv

If pip fails with `OSError: [Errno 19] No such device` on a shared filesystem,
its temporary response cache may require an unsupported memory mapping. The
following alternative installs the same pinned runtime requirements using uv.
It also keeps Python, the environment, caches and temporary files under one
chosen directory. Run this from the repository root on the download host.
The bootstrap shown here is for Linux x86-64.

```bash
# Choose an absolute directory with enough space for the environment and caches.
export RUN_ROOT="$PWD/.runtime"
export TMPDIR="$RUN_ROOT/tmp"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export XDG_CACHE_HOME="$RUN_ROOT/cache"
export XDG_CONFIG_HOME="$RUN_ROOT/config"
export XDG_DATA_HOME="$RUN_ROOT/data"
export XDG_STATE_HOME="$RUN_ROOT/state"
export UV_CACHE_DIR="$RUN_ROOT/cache/uv"
export UV_PYTHON_INSTALL_DIR="$RUN_ROOT/python"
export UV_PYTHON_BIN_DIR="$RUN_ROOT/bin"
export UV_LINK_MODE=copy
export PIP_CACHE_DIR="$RUN_ROOT/cache/pip"
export HF_HOME="$RUN_ROOT/cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export TORCH_HOME="$RUN_ROOT/cache/torch"
export CUDA_CACHE_PATH="$RUN_ROOT/cache/cuda"
export TRITON_CACHE_DIR="$RUN_ROOT/cache/triton"
export NUMBA_CACHE_DIR="$RUN_ROOT/cache/numba"
export MPLCONFIGDIR="$RUN_ROOT/cache/matplotlib"
export PYTHONPYCACHEPREFIX="$RUN_ROOT/cache/pycache"
export PYTHONNOUSERSITE=1
export JOBLIB_TEMP_FOLDER="$RUN_ROOT/tmp/joblib"
mkdir -p "$TMPDIR" "$RUN_ROOT/bin" "$JOBLIB_TEMP_FOLDER"

curl -fL --retry 3 \
  https://github.com/astral-sh/uv/releases/download/0.13.9/uv-x86_64-unknown-linux-gnu.tar.gz \
  -o "$RUN_ROOT/uv.tar.gz"
printf '%s  %s\n' \
  a7fbaff2b9a271d85c1bdb540941090fd1ce011797b4abeb48e4dcd39c2471d5 \
  "$RUN_ROOT/uv.tar.gz" | sha256sum -c -
tar -xzf "$RUN_ROOT/uv.tar.gz" --strip-components=1 -C "$RUN_ROOT/bin"
"$RUN_ROOT/bin/uv" python install 3.12.16 --no-bin
"$RUN_ROOT/bin/uv" venv --python 3.12.16 --no-python-downloads "$RUN_ROOT/env"
"$RUN_ROOT/bin/uv" pip install --python "$RUN_ROOT/env/bin/python" \
  --index-url https://pypi.org/simple pip==26.3 -r requirements.txt
source "$RUN_ROOT/env/bin/activate"
python scripts/setup_dependencies.py
python scripts/check_environment.py --cpu-only
```

Keep these environment exports when downloading weights or running evaluation;
setting them in a shell file under `RUN_ROOT` makes them easy to reload. They do
not change `HOME` or global Conda/Git settings. The dataset and output roots are
controlled separately by `--data-root`, `--download-dir`, and `--output-dir`.
If downloads and GPU evaluation use different hosts, confirm that the checkout,
environment and data paths are available on both. On the GPU host, activate the
same environment and run `python scripts/check_environment.py` before evaluation.

Git is required. Open3D may require the system libraries `libgomp1`, `libgl1` and
`libglib2.0-0` in minimal Linux containers. Install them using the host's package
manager if its import reports a missing shared library.

## Source and package boundaries

`configs/upstream_sources.json` pins the five model repositories, UniCeption
0.1.7, and DTUeval-python to exact commits. The setup script downloads these
sources into the ignored `third_party/` directory and writes a path-registration
file inside the active environment. Keep this checkout in place; rerun setup in
a fresh environment if you move it. Existing source changes are rejected instead
of being overwritten. `--check` verifies sources without downloads or writes.
`--source-cache /path/to/repositories` can reuse clean Git objects from existing
clones without modifying those clones.

The script applies `patches/da3-benchmark-utils.patch` to the exact DA3 revision
and records the patch hash. This is the benchmark worker-control patch described
in [the dataset documentation](datasets.md). Model source is not patched.

The common requirements cover the released image-only inference and benchmark
paths. Upstream training, web demos, Rerun visualization and Gaussian rendering
are outside this release. In particular, MapAnything's full package metadata
requires Rerun 0.24.1 and NumPy 2, which conflicts with VGGT/DA3/Ω's NumPy 1
requirements. We load the pinned source packages directly and install the
explicit runtime dependencies, rather than installing those unrelated extras
or overriding their metadata. There are no broken installed model distributions
to suppress from `pip check`. Do not run upstream `pip install -e .` or install
their `all` extras into this environment.

DA3's API imports several export helpers even when exporting is disabled, so
MoviePy 1.0.3, e3nn, PyCOLMAP and image/video libraries remain in the common
requirements. A warning about the optional `gsplat` renderer is expected; the
released inference uses `infer_gs=False`. Pi3 uses its upstream PyTorch RoPE2D
fallback, so its optional custom CUDA extension is not required by this setup.

## Official checkpoints

Review each upstream model's terms in [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md).
Download just the models you plan to use:

```bash
python scripts/download_checkpoints.py --model vggt
python scripts/download_checkpoints.py --model pi3
python scripts/download_checkpoints.py --model da3
python scripts/download_checkpoints.py --model mapanything
python scripts/download_checkpoints.py --model vggt-omega
# Or explicitly select all five:
python scripts/download_checkpoints.py --model all
```

The manifest pins official Hugging Face revisions, byte counts and SHA-256
hashes. Existing files are verified, never silently replaced. By default,
downloads use Hugging Face for the four ungated models and the
verified [ModelScope mirror](https://modelscope.cn/models/facebook/VGGT-Omega)
for VGGT-Ω. Both sources are pinned to revisions and must match the manifest's
exact byte counts and SHA-256 hashes. A checkpoint with a different hash is
rejected, even if its model name is the same. ModelScope files are staged and
verified in the destination directory; Hugging Face downloads also use its cache.
Allow space for both the cache and final files. Use `--output-dir` to choose a
different checkpoint root and pass the corresponding paths to inference.

To select the verified mirror explicitly:

```bash
python scripts/download_checkpoints.py --model vggt-omega --source modelscope
```

To use Hugging Face for VGGT-Ω instead, obtain access from its
[official model page](https://huggingface.co/facebook/VGGT-Omega), make an
authorized token available through `HF_TOKEN` or HF login, and pass
`--source huggingface`. The downloader never prints or saves a token.
All upstream checkpoint license terms still apply when using a mirror.

To verify weights you already have without making any network requests:

```bash
python scripts/download_checkpoints.py --model all --check-only
```

Dataset preparation and protocols are documented in
[datasets.md](datasets.md). The [quick demo](../demo/README.md) includes ten DyCheck RGB-D pairs and uses only the VGGT checkpoint.
