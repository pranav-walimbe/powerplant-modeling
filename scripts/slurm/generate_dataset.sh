#!/bin/bash
#SBATCH --job-name=generate-dataset
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export POLARS_MAX_THREADS="${SLURM_CPUS_PER_TASK}"

srun "${no2_python}" -u -m preprocessing.generate_dataset "$@"

if [[ "${DATASET_GENERATION_STAGE:-generate}" == "finalize" && -n "${NO2_RESULTS_EMAIL:-}" ]]; then
    source scripts/slurm/send_artifacts.sh
    result_job_id="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}"
    vis_dir=$("${no2_python}" -c 'from pathlib import Path; from config import VIS_DIR; print(Path(VIS_DIR).resolve())')
    diagnostic="${vis_dir}/dataset-window-behavior-${result_job_id}.png"
    printf 'Dataset generation completed successfully.\nDiagnostic: %s\n' "${diagnostic}" \
        | no2_send_artifacts "${NO2_RESULTS_EMAIL}" "NO2 post-filter dataset diagnostic (${result_job_id})" "${diagnostic}"
fi
