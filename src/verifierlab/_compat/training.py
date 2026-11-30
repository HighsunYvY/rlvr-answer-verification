"""Compatibility for verifierlab.training."""
import sys

from verifierlab.learning import training

sys.modules[__name__] = training
