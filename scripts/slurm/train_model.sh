#!/bin/bash
#SBATCH --job-name=train-no2-classifier
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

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

srun "${no2_python}" -u -m modeling.train \
    --device cuda \
    --completed-raster-dir "${node_work_dir}/filled-rasters" \
    --batch-size 128 \
    --epochs 100 \
    --seasonal-epochs 75 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --prefetch-factor 2 \
    --seed 42 \
    --model-width 64 \
    --head-dim 48 \
    --dropout 0.20 \
    --learning-rate 6.0378112892784365e-5 \
    --weight-decay 1e-4 \
    --gradient-clip-norm 5.0 \
    --scheduler-patience 5 \
    --scheduler-factor 0.50 \
    --early-stop-patience 10 \
    | tee "${node_work_dir}/training.log"
if [[ -z "${NO2_RESULTS_EMAIL:-}" ]]; then
    exit 0
fi
echo "Training command completed; locating result artifacts"

run_dir="$(sed -n 's/^Training .*; outputs: //p' "${node_work_dir}/training.log" | tail -n 1)"
if [[ -z "${run_dir}" ]]; then
    echo "Could not determine the model run directory from the training output." >&2
    exit 1
fi

echo "Emailing seasonal and vision-model results"
bash scripts/slurm/email_model_results.sh \
    "${run_dir}" \
    "${SLURM_JOB_ID}" \
    "${NO2_RESULTS_EMAIL}"
