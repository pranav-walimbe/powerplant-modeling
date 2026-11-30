#!/bin/bash
#SBATCH --job-name=optimize-no2-transport
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=<EMAIL>
#SBATCH --output=/global/home/users/<USER>/no2-modeling/logs/%x-%j.log
#SBATCH --error=/global/home/users/<USER>/no2-modeling/logs/%x-%j.err

set -euo pipefail

repo_root="/global/home/users/<USER>/no2-modeling"
cd "${repo_root}"
module load python/3.11.6-gcc-11.4.0
source .venv/bin/activate
export PYTHONPATH="${repo_root}/src:${repo_root}/src/delta-model"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="/global/home/users/<USER>/.cache/matplotlib"
mkdir -p "${MPLCONFIGDIR}"
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"

srun python -u -m modeling.transport_optimize \
    --train-samples 10000 \
    --validation-samples 2500 \
    --batch-size 256 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --seed 42
