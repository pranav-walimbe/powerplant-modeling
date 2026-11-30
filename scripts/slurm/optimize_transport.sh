#!/bin/bash
#SBATCH --job-name=optimize-no2-transport
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLBACKEND=Agg
if [[ -n "${MPLCONFIGDIR:-}" ]]; then
    mkdir -p -- "${MPLCONFIGDIR}"
fi
srun "${no2_python}" -u -m modeling.transport_optimize \
    --train-samples 10000 \
    --validation-samples 2500 \
    --batch-size 256 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --seed 42 \
    "$@"
