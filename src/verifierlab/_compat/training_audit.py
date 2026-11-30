"""Compatibility for verifierlab.training_audit."""
import sys

from verifierlab.diagnostics import training_audit

sys.modules[__name__] = training_audit
