"""Compatibility for verifierlab.analysis."""
import sys

from verifierlab.diagnostics import analysis

sys.modules[__name__] = analysis
