"""Compatibility for verifierlab.repair_policy."""
import sys

from verifierlab.learning import repair_policy

sys.modules[__name__] = repair_policy
