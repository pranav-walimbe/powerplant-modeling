#!/bin/bash
#SBATCH --job-name=tempo_l2_v04
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --time=72:00:00

set -euo pipefail

source "${NO2_REPOSITORY_DIR:-${PWD}}/scripts/slurm/job_env.sh"

"${no2_python}" -c 'from config import TEMPO_LEVEL, TEMPO_VERSION
if (TEMPO_LEVEL, TEMPO_VERSION) != ("L2", "V04"):
    raise SystemExit(f"Expected L2 V04, found {TEMPO_LEVEL} {TEMPO_VERSION}")'

srun "${no2_python}" -u src/data-scraping/scrape_tempo.py
