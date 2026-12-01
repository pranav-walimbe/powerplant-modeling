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
#SBATCH --output=/path/to/powerplant-modeling/logs/%x-%j.log
#SBATCH --error=/path/to/powerplant-modeling/logs/%x-%j.err

set -euo pipefail

cd "/path/to/powerplant-modeling"
module load python/3.11.6-gcc-11.4.0
source .venv/bin/activate
export PYTHONPATH="/path/to/powerplant-modeling/src:/path/to/powerplant-modeling/src/delta-model"

# Slurm 22.05 and later stopped propagating --cpus-per-task into srun
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"

srun python -u -m preprocessing.tempo_mapping index "$@"
