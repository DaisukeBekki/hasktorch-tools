#!/usr/bin/env bash
# gsv：自分でビルドした libtorch（build-source.sh）で hasktorch と hasktorch-tools をビルドし直す。
# stack は環境変数の違いに気づかず、バイナリ版で作った libtorch-ffi を使い回してしまう。
# そこで hasktorch を別の場所に取り出し、パスで指定する（＝このプロジェクトだけの libtorch-ffi を作る）。
set -euo pipefail
source "$HOME/.bashrc.d/hasktorch.sh"
export PATH="$HOME/.local/bin:$PATH"
export LIBTORCH_USE_SYSTEM=1 LIBTORCH_SYSTEM_PREFIX="$HOME/.local/opt/libtorch-2.9.1-cu128-src"
S=$HOME/program/hasktorch-setup; H=$S/hasktorch-src; T=$S/tools-src
[ -d "$H" ] || git -C "$HASKTORCH" worktree add --detach "$H" HEAD
if [ ! -d "$T" ]; then
  mkdir "$T"; tar c -C "$HOME/program/hasktorch-tools" --exclude=.stack-work --exclude=stack.yaml.lock . | tar x -C "$T"
fi
cat > "$T/stack.yaml" <<Y
resolver: lts-23.28
flags:
  libtorch-ffi:
    cuda: true
extra-deps:
  - $H/codegen
  - $H/libtorch-ffi
  - $H/libtorch-ffi-helper
  - $H/hasktorch
  - git: https://github.com/DaisukeBekki/nlp-tools
    commit: 9add6c5053906962b9dc321278806d78f24a038e
allow-newer: true
configure-options:
  \$targets:
  - --enable-executable-dynamic
  - --enable-shared
Y
cd "$T"
echo "== $(date) libtorch=$LIBTORCH_SYSTEM_PREFIX"
stack build --jobs 32 --test --no-run-tests
O=$S/gpu-run-src; mkdir -p "$O"; cp setup/check-gpu.hs "$O/"
stack exec --package hasktorch -- ghc -dynamic -threaded -outputdir "$O" -o "$O/check-gpu" "$O/check-gpu.hs"
echo "== どの libtorch・cuDNN を使うか"; ldd "$O/check-gpu" | grep -E 'libtorch_cuda|libc10|cudnn|cudart|not found'
echo "== $(date) BUILD OK"
