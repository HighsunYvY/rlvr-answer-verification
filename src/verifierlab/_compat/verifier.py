"""Compatibility for verifierlab.verifier."""
import sys

from verifierlab.scoring import verifier

sys.modules[__name__] = verifier
