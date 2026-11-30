"""Compatibility for verifierlab.evaluate."""
import sys

from verifierlab.scoring import evaluate

sys.modules[__name__] = evaluate
