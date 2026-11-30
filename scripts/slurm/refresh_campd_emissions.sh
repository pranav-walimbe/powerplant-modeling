#!/bin/bash
#SBATCH --job-name=refresh_campd
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=24:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"

srun "${no2_python}" -u src/data-scraping/scrape_emissions.py
