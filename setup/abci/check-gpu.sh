#!/bin/bash
# 投げ方：qsub -P <ABCI のグループ> setup/abci/check-gpu.sh
#PBS -q rt_HG
#PBS -l select=1
#PBS -l walltime=0:30:00
#PBS -N htools-gpu
#PBS -j oe
# ABCI：GPU の確認。build.sh が終わってから走らせる（ビルドはしない）
set -euo pipefail
source /etc/profile.d/modules.sh
module load gcc/13.2.0
source "$HOME/.bashrc.d/hasktorch.sh"
export PATH="$HOME/.local/bin:$PATH" LANG=C.UTF-8 OMP_NUM_THREADS=4
echo "== $(date) $(hostname)"; nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
"$HOME/program/hasktorch-setup/gpu-run/check-gpu"
DEVICE=cuda:0 bash "$HOME/program/hasktorch-tools/setup/run-checks.sh" "$HOME/program/hasktorch-tools" "$HOME/program/hasktorch-setup/gpu-run"
echo "== $(date) ALL OK"
