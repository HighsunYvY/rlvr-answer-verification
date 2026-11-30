"""Compatibility for verifierlab.shuffle_audit."""
import sys

from verifierlab.diagnostics import shuffle_audit

sys.modules[__name__] = shuffle_audit
