"""Generate the preprint version of the sample-construction paper figure."""

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from config import VIS_DIR  # noqa: E402
from scripts.visuals.common.plot_sample_construction import generate  # noqa: E402

OUTPUT_STEM = Path(VIS_DIR) / "preprint" / "sample-construction"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory containing the run files for this plot.")
    arguments = parser.parse_args()
    generate(
        OUTPUT_STEM,
        run_dir=arguments.run_dir,
        figure_size=(7.15, 2.32),
        nox_delta_scale=1.0,
        nox_delta_units="lb/hr",
        nox_delta_decimals=1,
    )
