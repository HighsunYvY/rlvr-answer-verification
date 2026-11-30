"""Compatibility for verifierlab.attribution."""
import sys

from verifierlab.diagnostics import attribution

sys.modules[__name__] = attribution
