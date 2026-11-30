#!/bin/bash
#SBATCH --job-name=scrape_locations
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=08:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"

srun "${no2_python}" -u src/data-scraping/scrape_locations.py
