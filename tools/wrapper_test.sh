#!/usr/bin/env bash
# Builds and runs wrapper_test.c: the C wrapper on its own, with AddressSanitizer and Metal's API
# validation. Works in a new folder. Needs a Mac; with Xcode it also tests a compiled library.
#   tools/wrapper_test.sh [seed]      # the seed chooses the damage to the requests
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
wrapper="$root/src/dangerous_exposure_source/gpu/silica_gpu.c"
work="$(mktemp -d "${TMPDIR:-/tmp}/silica-gpu-test.XXXXXX")"
trap 'rm -rf "$work"' EXIT
"${CC:-clang}" -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=undefined \
  -mmacosx-version-min="${MACOS_MIN_VERSION:-26.0}" \
  -DSILICA_GPU_C="\"$wrapper\"" -o "$work/wrapper_test" "$root/tools/wrapper_test.c"
mkdir "$work/run"
cd "$work/run"
cat > good.metal <<'M'
kernel void scale(device float *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] *= 2; }
M
xcrun metal -o good.metallib good.metal 2>/dev/null || rm -f good.metallib
MTL_DEBUG_LAYER=1 MTL_DEBUG_LAYER_ERROR_MODE=assert "$work/wrapper_test" "$@"
"$work/wrapper_test" "$@"   # as programs run it
