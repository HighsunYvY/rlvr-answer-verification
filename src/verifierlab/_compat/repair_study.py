"""Compatibility for verifierlab.repair_study."""
import sys

from verifierlab.diagnostics import repair_study

sys.modules[__name__] = repair_study
