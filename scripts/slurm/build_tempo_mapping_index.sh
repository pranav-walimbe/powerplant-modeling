#!/bin/bash
#SBATCH --job-name=tempo_map_index
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"

srun "${no2_python}" -u -m preprocessing.tempo_mapping index "$@"
