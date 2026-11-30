#!/usr/bin/env bash

# Batch scripts inherit the environment and working directory from sbatch.
repo_dir=$(cd -- "${NO2_REPOSITORY_DIR:-${PWD}}" && pwd -P)
cd -- "${repo_dir}"
export NO2_REPOSITORY_DIR="${repo_dir}"
no2_python="${NO2_PYTHON:-python}"

# Use the checkout selected for the job, including when it is not installed editable.
source_root="${EXPERIMENT_SOURCE_ROOT:-${repo_dir}}"
export PYTHONPATH="${source_root}/src:${source_root}/src/delta-model${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${SLURM_CPUS_PER_TASK:-}" ]]; then
    export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"
fi

no2_work_directory() {
    local scratch_dir="${NO2_JOB_TMP_DIR:-${SLURM_TMPDIR:-${TMPDIR:-}}}"
    if [[ -z "${scratch_dir}" ]]; then
        echo "Set NO2_JOB_TMP_DIR to a writable scratch directory for this job." >&2
        return 1
    fi
    mktemp -d -- "${scratch_dir%/}/no2-${SLURM_JOB_ID:?SLURM_JOB_ID is not set}.XXXXXX"
}

no2_stage_split_metadata() {
    local work_dir="$1" dataframe_dir staging_dir attempt
    dataframe_dir=$("${no2_python}" -c 'from pathlib import Path; from config import DATASET_DF; print(Path(DATASET_DF).resolve())')
    if [[ ! -d "${dataframe_dir}" ]]; then
        echo "Configured split metadata directory does not exist: ${dataframe_dir}" >&2
        return 1
    fi
    for attempt in 1 2 3; do
        staging_dir="${work_dir}/dataframes-stage-${attempt}"
        if cp -a -- "${dataframe_dir}" "${staging_dir}"; then
            mv -- "${staging_dir}" "${work_dir}/dataframes" || return
            export NO2_DATASET_DF="${work_dir}/dataframes"
            return
        fi
        if ((attempt < 3)); then
            sleep 10
        fi
    done
    echo "Could not stage split metadata from ${dataframe_dir}" >&2
    return 1
}
