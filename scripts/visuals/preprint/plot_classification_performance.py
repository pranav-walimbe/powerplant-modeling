"""Generate the preprint classification performance figures."""

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY_ROOT))

from config import VIS_DIR  # noqa: E402
from scripts.visuals.common.plot_classification_performance import generate  # noqa: E402

OUTPUT_DIR = Path(VIS_DIR) / "preprint"


if __name__ == "__main__":
    generate(OUTPUT_DIR)
