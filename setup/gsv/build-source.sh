#!/usr/bin/env bash
# gsv：PyTorch 2.9.1 をソースからビルドし、libtorch を $PREFIX に入れる。tmux の中で走らせる。
# CUDA 12.8.1 と cuDNN 9.8.0 は、公式の cu128 版のビルドと同じ版。
# 途中で止まっても、もう一度走らせれば続きから進む。
set -euo pipefail
VER=2.9.1
CUDA=/opt/cuda/12.8.1
CUDNN=$HOME/.local/opt/cudnn-9.8.0.87-cuda12
PREFIX=$HOME/.local/opt/libtorch-$VER-cu128-src
WORK=/var/tmp/$USER-pytorch-$VER          # gsv のローカルディスク（ホームは NFS で遅い）
VENV=hasktorch-build                      # pyenv の virtualenv。lightblue の lb とは別
ARCH=12.0                                 # Blackwell (RTX PRO 6000)。H200 は 9.0、B200 は 10.0
JOBS=48
export PYENV_ROOT="$HOME/.pyenv"; export PATH="$PYENV_ROOT/bin:$PATH"
step(){ echo "== $(date '+%F %T') $*"; }

step "python"
PYV=$PYENV_ROOT/versions/$VENV
[ -d "$PYV" ] || pyenv virtualenv 3.12.8 $VENV
"$PYV/bin/pip" install -q 'setuptools>=70.1.0,<80.0' ninja numpy packaging pyyaml requests six typing-extensions \
  mkl-static==2024.2.0 mkl-include==2024.2.0

step "cudnn"
if [ ! -f "$CUDNN/include/cudnn.h" ]; then
  T=$(mktemp -d); N=cudnn-linux-x86_64-9.8.0.87_cuda12-archive
  curl -fsSL -o "$T/c.tar.xz" https://developer.download.nvidia.com/compute/cudnn/redist/cudnn/linux-x86_64/$N.tar.xz
  mkdir -p "$CUDNN"; tar xJf "$T/c.tar.xz" -C "$CUDNN" --strip-components=1; rm -r "$T"
fi

step "source"
mkdir -p "$WORK"; chmod 700 "$WORK"
[ -d "$WORK/pytorch/.git" ] || git clone -q --depth 1 -b v$VER https://github.com/pytorch/pytorch "$WORK/pytorch"
git -C "$WORK/pytorch" submodule update --init --recursive --depth 1 --jobs 8 -q

step "configure"
export PATH="$PYV/bin:$CUDA/bin:$PATH" CUDA_HOME=$CUDA CUDNN_ROOT=$CUDNN TORCH_CUDA_ARCH_LIST=$ARCH
export CMAKE_PREFIX_PATH=$PYV
cmake -S "$WORK/pytorch" -B "$WORK/build" -GNinja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$PREFIX" \
  -DPython_EXECUTABLE="$PYV/bin/python" -DPYTHON_EXECUTABLE="$PYV/bin/python" \
  -DBUILD_PYTHON=OFF -DBUILD_TEST=OFF -DBLAS=MKL \
  -DUSE_CUDA=ON -DUSE_CUDNN=ON -DCUDA_TOOLKIT_ROOT_DIR=$CUDA -DCUDNN_ROOT="$CUDNN" \
  -DUSE_MAGMA=OFF -DUSE_DISTRIBUTED=OFF -DUSE_KINETO=OFF -DUSE_NUMA=OFF

step "build -j$JOBS"
nice -n 10 ninja -C "$WORK/build" -j $JOBS install
echo "$VER+cu128-src" > "$PREFIX/build-version"
step "BUILD OK"
