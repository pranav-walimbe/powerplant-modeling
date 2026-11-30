#!/bin/bash

set -euo pipefail

if [[ "$#" -ne 3 ]]; then
    echo "Usage: $0 RUN_DIR JOB_ID RECIPIENT" >&2
    exit 2
fi

run_dir="$1"
job_id="$2"
recipient="$3"
source "$(dirname -- "${BASH_SOURCE[0]}")/send_artifacts.sh"
run_dir=$(cd -- "${run_dir}" && pwd -P)
printf 'NO2 classification training completed successfully.\nRun: %s\nJob: %s\n' "${run_dir}" "${job_id}" \
    | no2_send_artifacts "${recipient}" "NO2 classification results (${job_id})" \
        "${run_dir}/split_class_f1.png" "${run_dir}/split_class_accuracy.png" \
        "${run_dir}/training_curves.png" "${run_dir}/performance_by_characteristic.png"
