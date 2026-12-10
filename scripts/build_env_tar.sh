#!/bin/bash
# Build a self-contained Python environment on node-local disk and pack it into one tar.zst. Shared file systems
# are slow with the ~100k small files of torch, so jobs unpack the archive onto local disk instead of running from
# a .venv (scripts/gpu_job.pbs).
#
#   scripts/build_env_tar.sh        # this package and its dependencies -> .cache/envs/mtsidon-env.tar.zst
#
# The env is a relocatable python-build-standalone interpreter with the packages installed into it:
# <dir>/bin/python3 runs from wherever it is extracted. The build directory is removed once the tar is written
# (KEEP_BUILD=1 keeps it).
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD
NAME=mtsidon-env
PYVER=3.12
BUILD_ROOT="${BUILD_ROOT:-${TMPDIR:-/tmp}/mtsidon-env-build-$USER}"
OUT_DIR="$REPO/.cache/envs"
ZSTD="$(command -v zstd || echo "$HOME/miniconda3/bin/zstd")"

export UV_CACHE_DIR="$BUILD_ROOT/uv-cache"  # keep the cache off the shared file system too
export UV_PYTHON_INSTALL_DIR="$BUILD_ROOT/pythons"
ENV="$BUILD_ROOT/$NAME"
rm -rf "$ENV"
mkdir -p "$BUILD_ROOT" "$OUT_DIR"

uv python install "$PYVER"
# resolve symlinks: uv also creates a minor-version alias directory that links to the real install
cp -a "$(dirname "$(dirname "$(readlink -f "$(uv python find "$PYVER" --managed-python)")")")" "$ENV"
test ! -L "$ENV"
rm -f "$ENV"/lib/python3.12/EXTERNALLY-MANAGED
PY="$ENV/bin/python3"

(cd "$REPO" && uv export --frozen --no-hashes --no-emit-project --all-groups -o "$BUILD_ROOT/$NAME.txt")
uv pip install --python "$PY" -r "$BUILD_ROOT/$NAME.txt"
"$PY" -c "import torch, tensorrt, triton, transformers, sys; print(sys.version.split()[0], 'torch', torch.__version__, torch.version.cuda, 'tensorrt', tensorrt.__version__, 'triton', triton.__version__, 'transformers', transformers.__version__)"

tar -C "$BUILD_ROOT" -cf - "$NAME" | "$ZSTD" -T16 -3 -q -o "$OUT_DIR/$NAME.tar.zst.tmp" -f
mv "$OUT_DIR/$NAME.tar.zst.tmp" "$OUT_DIR/$NAME.tar.zst"
ls -lh "$OUT_DIR/$NAME.tar.zst"
if [ "${KEEP_BUILD:-0}" = 1 ]; then
  echo "local copy (usable on this node): $PY"
else
  rm -rf "$BUILD_ROOT"
fi
