"""Compatibility for verifierlab.sft."""
import sys

from verifierlab.learning import sft

sys.modules[__name__] = sft
