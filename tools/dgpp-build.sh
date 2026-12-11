#!/bin/bash
# Build HawkBearPig/dgpp @b3a0f997 (reviewed read-only by the operator) on spark-max as user: no sudo, no apt, no
# setup.py/setup.sh. Release preset (dgpp_serve_app), video input off (no FFmpeg dev files on the node; still images,
# text, tools unaffected). PCRE2: no system dev files, so CMake fetches its SHA256-pinned source archive (cmake/pcre2.cmake).
set -euo pipefail
ssh -o BatchMode=yes spark-max 'set -euo pipefail
cd ~/ergo-dgpp/dgpp
test "$(git rev-parse HEAD)" = b3a0f9979b905f0c25b681eec1ab5075f69ca0c0
export PATH=/usr/local/cuda/bin:$PATH
echo "configure $(date -Is)"
cmake --preset release -DDGPP_ENABLE_VIDEO=OFF -DCUDAToolkit_ROOT=/usr/local/cuda 2>&1 | tail -25
echo "build $(date -Is)"
cmake --build build-release --target dgpp_serve_app -j 18 2>&1 | grep -E --line-buffered "error|Error|warning: unused|\[ *[0-9]+%\] Linking|Built target" | tail -60
ls -la build-release/apps/dgpp-serve build-release/dgpp-serve 2>/dev/null || find build-release -maxdepth 3 -name "dgpp-serve*" -type f -exec ls -la {} \;
echo "BUILD DONE $(date -Is)"'
