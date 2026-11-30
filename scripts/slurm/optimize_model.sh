#!/bin/bash
#SBATCH --job-name=optimize-no2-model
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg
if [[ -n "${MPLCONFIGDIR:-}" ]]; then
    mkdir -p -- "${MPLCONFIGDIR}"
fi

node_work_dir=$(no2_work_directory)
trap 'rm -rf -- "${node_work_dir}"' EXIT
no2_stage_split_metadata "${node_work_dir}"

srun "${no2_python}" -u -m modeling.optimize \
    --device cuda \
    --completed-raster-dir "${node_work_dir}/filled-rasters" \
    --trials "${HPO_TRIALS:-24}" \
    --batch-size 128 \
    --epochs 100 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --prefetch-factor 2 \
    --seed 42
