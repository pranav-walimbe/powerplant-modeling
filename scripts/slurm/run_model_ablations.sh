#!/bin/bash
#SBATCH --job-name=ablate-no2-model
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

node_work_dir=$(no2_work_directory)
trap 'rm -rf -- "${node_work_dir}"' EXIT
no2_stage_split_metadata "${node_work_dir}"

srun "${no2_python}" -u -m modeling.ablation \
    --device cuda \
    --completed-raster-dir "${node_work_dir}/filled-rasters" \
    | tee "${node_work_dir}/ablation.log"

if [[ -n "${NO2_RESULTS_EMAIL:-}" ]]; then
    source scripts/slurm/send_artifacts.sh
    run_dir=$(sed -n 's/^Running ablation study .*; outputs: //p' "${node_work_dir}/ablation.log" | tail -n 1)
    if [[ -z "${run_dir}" ]]; then
        echo "Could not determine the ablation run directory." >&2
        exit 1
    fi
    printf 'NO2 input ablation completed successfully.\nRun: %s\nJob: %s\n' "${run_dir}" "${SLURM_JOB_ID}" \
        | no2_send_artifacts "${NO2_RESULTS_EMAIL}" "NO2 ablation results (${SLURM_JOB_ID})" "${run_dir}/ablation_summary.txt"
fi
