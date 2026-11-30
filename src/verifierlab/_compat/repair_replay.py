"""Compatibility for verifierlab.repair_replay."""
import sys

from verifierlab.diagnostics import repair_replay

sys.modules[__name__] = repair_replay
