#!/bin/bash
#SBATCH --job-name=transport-sweep
#SBATCH --account=fc_nitrates
#SBATCH --partition=savio4_htc
#SBATCH --qos=savio_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=pranav.walimbe@berkeley.edu
#SBATCH --output=/global/home/users/pranavwalimbe/no2-modeling/logs/%x-%j.log
#SBATCH --error=/global/home/users/pranavwalimbe/no2-modeling/logs/%x-%j.err

set -euo pipefail

cd "/global/home/users/pranavwalimbe/no2-modeling"
module load python/3.11.6-gcc-11.4.0
source .venv/bin/activate
export PYTHONPATH="/global/home/users/pranavwalimbe/no2-modeling/src:/global/home/users/pranavwalimbe/no2-modeling/src/delta-model"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MPLBACKEND=Agg
export MPLCONFIGDIR="/global/home/users/pranavwalimbe/.cache/matplotlib"
export SRUN_CPUS_PER_TASK="${SLURM_CPUS_PER_TASK}"

output_dir="/global/home/users/pranavwalimbe/vis/transport-sweep-${SLURM_JOB_ID}"
summary_path="${output_dir}/transport_sweep_summary.png"
mkdir -p "${output_dir}" "${MPLCONFIGDIR}"

srun python -u src/eda/transport_parameter_sweep.py \
    --train-samples 10000 \
    --validation-samples 2500 \
    --batch-size 256 \
    --workers "${SLURM_CPUS_PER_TASK}" \
    --seed 42 \
    --output-dir "${output_dir}"

bash scripts/slurm/email_transport_sweep.sh \
    "${summary_path}" \
    "${SLURM_JOB_ID}" \
    "pranav.walimbe@berkeley.edu"
