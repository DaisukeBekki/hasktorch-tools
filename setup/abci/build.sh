#!/bin/bash
# 投げ方：qsub -P <ABCI のグループ> setup/abci/build.sh
#PBS -q rt_HC
#PBS -l select=1
#PBS -l walltime=2:00:00
#PBS -N htools-build
#PBS -j oe
# ABCI：hasktorch-tools と依存先をビルドし、CPU で確かめる（公式の libtorch を使う版）
set -euo pipefail
source /etc/profile.d/modules.sh
module load gcc/13.2.0            # システムの gcc は 11.5。CUDA・cuDNN は libtorch に同梱
source "$HOME/.bashrc.d/hasktorch.sh"
export PATH="$HOME/.local/bin:$PATH" LANG=C.UTF-8 OMP_NUM_THREADS=4
R=$HOME/program/hasktorch-tools; cd "$R"
echo "== $(date) $(hostname) gcc $(gcc -dumpfullversion) stack $(stack --numeric-version)"
stack build --jobs 16 --test --no-run-tests
echo "== $(date) BUILD OK"
O=$HOME/program/hasktorch-setup/gpu-run; mkdir -p "$O"; cp setup/check-gpu.hs "$O/"
stack exec --package hasktorch -- ghc -dynamic -threaded -outputdir "$O" -o "$O/check-gpu" "$O/check-gpu.hs"
echo "== $(date) check-gpu compiled"
# デバイスだけ CPU に変えた写しで確かめる
C=$HOME/program/hasktorch-setup/tools-cpu
[ -e "$C" ] || cp -a "$R" "$C"
cd "$C"
grep -rl 'Device CUDA 0' app test | xargs -r sed -i 's/Device CUDA 0/Device CPU 0/'
stack build --jobs 16 --test --no-run-tests
bash "$R/setup/run-checks.sh" "$C" "$HOME/program/hasktorch-setup/cpu-run"
echo "== $(date) ALL OK"
