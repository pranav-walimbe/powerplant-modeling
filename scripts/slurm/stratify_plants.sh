#!/bin/bash
#SBATCH --job-name=stratify-plants
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"

vis_dir=$("${no2_python}" -c 'from pathlib import Path; from config import VIS_DIR; print(Path(VIS_DIR).resolve())')
diagnostic="${vis_dir}/stratification-window-behavior-${SLURM_JOB_ID}.png"
monthly_prevalence="${vis_dir}/stratification-monthly-prevalence-${SLURM_JOB_ID}.png"
solar_hour_prevalence="${vis_dir}/stratification-solar-hour-prevalence-${SLURM_JOB_ID}.png"
aoi_characteristics_plot="${vis_dir}/stratification-aoi-characteristics-${SLURM_JOB_ID}.png"
aoi_characteristics_table="${vis_dir}/stratification-aoi-characteristics-${SLURM_JOB_ID}.csv"
aoi_selection_table="${vis_dir}/stratification-aoi-selection-${SLURM_JOB_ID}.csv"

srun "${no2_python}" -u -m preprocessing.stratify_plants \
    --diagnostic-output "${diagnostic}" \
    --monthly-prevalence-output "${monthly_prevalence}" \
    --solar-hour-prevalence-output "${solar_hour_prevalence}" \
    --aoi-characteristics-plot "${aoi_characteristics_plot}" \
    --aoi-characteristics-output "${aoi_characteristics_table}" \
    --aoi-selection-output "${aoi_selection_table}" \
    "$@"

if [[ -n "${NO2_RESULTS_EMAIL:-}" ]]; then
    source scripts/slurm/send_artifacts.sh
    strat_dir=$("${no2_python}" -c 'from pathlib import Path; from config import STRAT_BASE_DIR; print(Path(STRAT_BASE_DIR).resolve())')
    train_records=$(($(wc -l < "${strat_dir}/train_records.csv") - 1))
    val_records=$(($(wc -l < "${strat_dir}/val_records.csv") - 1))
    test_records=$(($(wc -l < "${strat_dir}/test_records.csv") - 1))
    printf 'Window stratification completed.\nTrain: %s\nValidation: %s\nTest: %s\n' \
        "${train_records}" "${val_records}" "${test_records}" \
        | no2_send_artifacts "${NO2_RESULTS_EMAIL}" "NO2 stratification diagnostics (${SLURM_JOB_ID})" \
            "${diagnostic}" "${monthly_prevalence}" "${solar_hour_prevalence}" \
            "${aoi_characteristics_plot}" "${aoi_characteristics_table}" "${aoi_selection_table}"
fi
