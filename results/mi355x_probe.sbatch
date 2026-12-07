#!/bin/bash
#SBATCH --job-name=alex-roofline
#SBATCH --partition=gpu
#SBATCH --nodelist=vultr-1
#SBATCH --gres=gpu:mi355x:8
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=/home/alex/gpu-roofline/runs/%x-%j.out
set -uo pipefail
JOB_T0=$(date +%s)
cd ~/gpu-roofline
OUT=runs/$SLURM_JOB_ID; mkdir -p $OUT
{
  echo "== env"; date -u; hostname; git log --oneline -1
  echo "amdgpu driver: $(cat /sys/module/amdgpu/version)  ROCm: $(cat /opt/rocm/.info/version)"
  hipcc --version | head -2; uname -r
  rocminfo | grep -E "^\s+L2:|^\s+L3:" | head -2
} | tee $OUT/env.txt
rocm-smi --showuse --showpower --showclocks > $OUT/smi_before.txt 2>&1 || true

echo "== gpu_roofline (comprehensive, all tests)"
T0=$(date +%s)
./gpu_roofline --json $OUT/hw_mi355x.json --csv $OUT/mi355x.csv 2>&1 | tee $OUT/gpu_roofline.txt
echo "gpu_roofline rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $OUT/timing.txt
rocm-smi --showuse --showpower --showclocks > $OUT/smi_after.txt 2>&1 || true

echo "== gpu_roofline --only hbm,launch (partial-run check)"
T0=$(date +%s)
./gpu_roofline --only hbm,launch --json $OUT/hw_partial.json 2>&1 | tee $OUT/gpu_roofline_partial.txt
echo "partial rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $OUT/timing.txt

for e in exercises/0[1-4]_*; do
  [ -x "$e" ] && [ "${e%.cpp}" = "$e" ] || continue
  echo "== $e"; T0=$(date +%s)
  HIP_VISIBLE_DEVICES=0 timeout 300 ./$e 2>&1 | tee $OUT/$(basename $e).txt
  echo "$(basename $e) rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $OUT/timing.txt
done
echo "== 05 (2 GPUs)"; T0=$(date +%s)
HIP_VISIBLE_DEVICES=0,1 timeout 300 ./exercises/05_pcie_and_p2p_links 2>&1 | tee $OUT/05_pcie_and_p2p_links.txt
echo "05_pcie_and_p2p_links rc=${PIPESTATUS[0]} wall=$(( $(date +%s) - T0 ))s" | tee -a $OUT/timing.txt

for j in hw_mi355x hw_partial; do
  python3 -m json.tool $OUT/$j.json > /dev/null && echo "$j.json valid" || echo "$j.json INVALID"
done | tee -a $OUT/timing.txt
echo "job wall=$(( $(date +%s) - JOB_T0 ))s" | tee -a $OUT/timing.txt
echo "DONE -> $OUT"
