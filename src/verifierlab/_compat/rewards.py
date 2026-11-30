"""Compatibility for verifierlab.rewards."""
import sys

from verifierlab.learning import rewards

sys.modules[__name__] = rewards
