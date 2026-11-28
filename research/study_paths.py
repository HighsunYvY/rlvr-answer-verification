"""Locations for the post-training studies, independent of the original GPU hostname."""

import os
from pathlib import Path

DATA_DISK = Path(os.environ.get("VERIFIERLAB_DATA_DISK", ".")).expanduser().resolve()
FORMAL = DATA_DISK / "verifierlab-closeout-20261124"
MODEL = DATA_DISK / "verifierlab-20261122" / "model"
WORK = Path(os.environ.get("VERIFIERLAB_STUDY_WORK", "outputs/analysis")).expanduser().resolve()
NUMBER_WORK = WORK / "number-controls"
NATURAL_WORK = WORK / "natural-audit"


def gsm8k_main(preparation):
    """Relocate the snapshot revision recorded in the original preparation manifest."""
    revision = Path(preparation["snapshots"]["dataset"]["path"]).name
    return (
        FORMAL / "huggingface" / "hub" / "datasets--openai--gsm8k" / "snapshots" / revision / "main"
    )
