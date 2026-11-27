#!/usr/bin/env bash
# Install the frozen serving stack and build the pinned Resin package.
#
# Mirrors deploy/image.py. Requires CUDA 13.x, Python 3.12 and network access to
# PyPI and flashinfer.ai. Run from the repository root.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUST_VERSION="${RUST_VERSION:-1.100.0}"
PY="${PYTHON:-python3}"

command -v uv >/dev/null 2>&1 || "$PY" -m pip install --no-cache-dir uv==0.12.5

# The host's frozen stack, installed exactly as locked.
uv pip install --system --no-cache -r "$ROOT/deploy/common-stack.lock" --require-hashes

# Extras this arm's dependency list allows for the pinned Resin build.
uv pip install --system --no-cache blake3==1.0.9 maturin==1.14.1

# Prebuilt kernel artifacts for the pinned flashinfer-python 0.7.1 release.
uv pip install --system --no-cache --no-deps \
  --extra-index-url https://flashinfer.ai/whl flashinfer-cubin==0.7.1
uv pip install --system --no-cache --no-deps \
  --extra-index-url https://flashinfer.ai/whl/cu130 flashinfer-jit-cache==0.7.1+cu130

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
    sh -s -- -y --profile minimal --default-toolchain "$RUST_VERSION"
  # shellcheck disable=SC1091
  . "$HOME/.cargo/env"
fi

# Build resin from the vendored pinned source with a build-only manifest.
BUILD="$(mktemp -d)"
trap 'rm -rf "$BUILD"' EXIT
cp -r "$ROOT/upstream/crates" "$ROOT/upstream/resin" "$BUILD/"
cp "$ROOT/upstream/Cargo.toml" "$ROOT/upstream/Cargo.lock" \
   "$ROOT/upstream/README.md" "$ROOT/upstream/LICENSE" "$ROOT/upstream/NOTICE" "$BUILD/"
"$PY" -I "$ROOT/scripts/trim_resin_manifest.py" \
  "$ROOT/upstream/pyproject.toml" "$BUILD/pyproject.toml"
uv pip install --system --no-cache --no-build-isolation --no-deps "$BUILD"

"$PY" - <<'CHECK'
import resin
print("resin", resin.__version__)
CHECK
