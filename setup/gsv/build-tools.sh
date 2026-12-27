#!/usr/bin/env bash
# gsv：hasktorch-tools をビルドする。tmux の中で走らせる。GPU は使わない
set -euo pipefail
source "$HOME/.bashrc.d/hasktorch.sh"
export PATH="$HOME/.local/bin:$PATH"
cd "$HOME/program/hasktorch-tools"
echo "== $(date) libtorch=$LIBTORCH_VERSION+$LIBTORCH_CUDA_VERSION"
stack build --jobs 32 --test --no-run-tests
echo "== $(date) BUILD OK"
