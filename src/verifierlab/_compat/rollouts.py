"""Compatibility for verifierlab.rollouts."""
import sys

from verifierlab.scoring import rollouts

sys.modules[__name__] = rollouts
