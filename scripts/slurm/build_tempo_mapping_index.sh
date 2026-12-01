#!/bin/bash
#SBATCH --job-name=tempo_map_index
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=<EMAIL>
#SBATCH --output=<REPO_DIR>/logs/%x-%j.log
#SBATCH --error=<REPO_DIR>/logs/%x-%j.err

set -euo pipefail

cd "<REPO_DIR>"
module load python/3.11.6-gcc-11.4.0
source .venv/bin/activate
export PYTHONPATH="<REPO_DIR>/src:<REPO_DIR>/src/delta-model"

# Slurm 22.05 and later stopped propagating --cpus-per-task into srun
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"

srun python -u -m preprocessing.tempo_mapping index "$@"
