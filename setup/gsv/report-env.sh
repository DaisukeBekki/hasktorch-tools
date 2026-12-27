#!/usr/bin/env bash
# 動いた組み合わせ（スナップショット）を記録するための一覧。読むだけ
source "$HOME/.bashrc.d/hasktorch.sh"
L="$LIBTORCH_HOME/$LIBTORCH_VERSION/linux-x86_64/$LIBTORCH_CUDA_VERSION"
echo "host:       $(hostname)"
echo "os:         $(. /etc/os-release; echo "$PRETTY_NAME")"
echo "glibc:      $(ldd --version | head -1)"
echo "gcc:        $(gcc -dumpfullversion)"
echo "driver:     $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
echo "gpu:        $(nvidia-smi --query-gpu=name --format=csv,noheader | sort | uniq -c)"
echo "hasktorch:  $(git -C "$HASKTORCH" rev-parse HEAD)"
echo "stack:      $("$HOME/.local/bin/stack" --numeric-version)"
echo "libtorch:   $(cat "$L/build-version" 2>/dev/null)"
echo "cuda/cudnn: $(ls "$L/lib" | grep -iE 'cudart|cudnn|cublas|nccl' | tr '\n' ' ')"
