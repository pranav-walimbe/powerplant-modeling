#!/bin/bash

set -euo pipefail

repo_dir="${NO2_REPOSITORY_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}"
cd -- "${repo_dir}"
export NO2_REPOSITORY_DIR="${PWD}"

index_job_id="$(sbatch --parsable scripts/slurm/build_tempo_mapping_index.sh "$@")"
index_job_id="${index_job_id%%;*}"
observation_job_id="$(sbatch --parsable --dependency="afterok:${index_job_id}" scripts/slurm/build_tempo_mapping_observations.sh "$@")"

echo "TEMPO granule-index job: ${index_job_id}"
echo "TEMPO AOI-mapping array: ${observation_job_id}"
