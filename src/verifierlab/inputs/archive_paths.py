"""Locations for the post-training studies, independent of the original GPU hostname."""

import json
import os
from pathlib import Path

from verifierlab.utils import REPO_ROOT

DATA_DISK = Path(os.environ.get("VERIFIERLAB_DATA_DISK", ".")).expanduser().resolve()
FORMAL = DATA_DISK / "verifierlab-closeout-20261124"
MODEL = DATA_DISK / "verifierlab-20261122" / "model"
WORK = Path(
    os.environ.get("VERIFIERLAB_STUDY_WORK") or REPO_ROOT / "outputs/analysis"
).expanduser().resolve()
RUN = FORMAL / "runs/closeout-76c9f0a"
NUMBER_WORK = WORK / "number-controls"
NATURAL_WORK = WORK / "natural-audit"


def gsm8k_main(preparation):
    """Relocate the snapshot revision recorded in the original preparation manifest."""
    revision = Path(preparation["snapshots"]["dataset"]["path"]).name
    return (
        FORMAL / "huggingface" / "hub" / "datasets--openai--gsm8k" / "snapshots" / revision / "main"
    )


def records(path):
    """Stream one JSON object per archived line, preserving the recorded order."""
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)
