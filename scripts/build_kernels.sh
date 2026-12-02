#!/usr/bin/env bash
# Compile the cuda-oxide kernels (kernels/cuda) to PTX and install them into
# atomsim-cuda. Requires the cuda-oxide toolchain (cargo-oxide, Rust 1.99.1
# with rustc-dev, CUDA 13). The PTX targets sm_80, so one artifact serves
# Ampere through Blackwell; the driver compiles it for the GPU at load time.
#   scripts/build_kernels.sh [OUT_DIR]   (default crates/atomsim-cuda/ptx)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$(mkdir -p "${1:-$ROOT/crates/atomsim-cuda/ptx}" && cd "${1:-$ROOT/crates/atomsim-cuda/ptx}" && pwd)"
[ -f "$HOME/.config/atomsim/env.sh" ] && source "$HOME/.config/atomsim/env.sh"
cd "$ROOT/kernels/cuda"
MODULES="atomsim_kernels"
for m in $MODULES; do rm -f "$m.ptx"; done
touch src/main.rs
cargo oxide build --arch "${ATOMSIM_PTX_ARCH:-sm_80}"
for m in $MODULES; do
    cp "$m.ptx" "$OUT/$m.ptx"
    echo "installed $(wc -c < "$m.ptx") bytes of PTX: $OUT/$m.ptx"
done
