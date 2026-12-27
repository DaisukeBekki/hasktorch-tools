#!/usr/bin/env bash
# gsv：公式の libtorch（バイナリ）で hasktorch をビルドする。tmux の中で走らせる
set -euo pipefail
REV=85b64dce80948b60e9b541a39b2065dc33a027be
source "$HOME/.bashrc.d/hasktorch.sh"
export PATH="$HOME/.local/bin:$PATH"
[ -d "$HASKTORCH/.git" ] || git clone https://github.com/hasktorch/hasktorch.git "$HASKTORCH"
cd "$HASKTORCH"
git checkout --detach "$REV"
echo "== $(date) rev=$(git rev-parse HEAD) libtorch=$LIBTORCH_VERSION+$LIBTORCH_CUDA_VERSION $(gcc --version | head -1) $(stack --numeric-version)"
stack build --jobs 32 --flag libtorch-ffi:cuda codegen libtorch-ffi libtorch-ffi-helper hasktorch examples
echo "== $(date) BUILD OK"
