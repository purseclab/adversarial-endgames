#!/bin/bash
# Original SLURM job script for the GFlowNet training (submit from the repository root).

#SBATCH -A standby
#SBATCH --nodes=1 --gpus-per-node=1
#SBATCH --time=3:30:00
#SBATCH --cpus-per-task=8
#SBATCH --job-name gfn_legacy
#SBATCH -o gfn_legacy.out

cd legacy  # submit from the repository root
if [ $? -ne 0 ]; then
  echo "Failed to change directory to legacy"
  exit 1
fi

module load anaconda
module load use.own
module load conda-env/chess_gfn-py3.11.7

echo "Starting on..." $(date+'%d %m %y')
start=$(date +%s)

python -u main.py \
  --tb-path "../../../data/egtb" \
  --batch-size 256 \
  --log-frequency 20

end=$(date +%s)
runtime=$(($end-$start))
echo $runtime "seconds"
