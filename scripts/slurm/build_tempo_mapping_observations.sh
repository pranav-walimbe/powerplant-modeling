#!/bin/bash
#SBATCH --job-name=tempo_map_obs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00
#SBATCH --array=0-31%14

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"

srun "${no2_python}" -u -m preprocessing.tempo_mapping observations \
    --task-id "${SLURM_ARRAY_TASK_ID}" \
    --task-count 32 \
    "$@"
