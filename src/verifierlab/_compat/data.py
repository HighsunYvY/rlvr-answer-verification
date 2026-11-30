"""Compatibility for verifierlab.data."""
import sys

from verifierlab.inputs import data

sys.modules[__name__] = data
