"""Generate the preprint stratified performance figures."""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from config import VIS_DIR  # noqa: E402
from scripts.visuals.common.plot_stratified_performance import generate  # noqa: E402

OUTPUT_DIR = Path(VIS_DIR) / "preprint"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing the run files for this plot.")
    arguments = parser.parse_args()
    generate(OUTPUT_DIR, run_dir=arguments.run_dir)
