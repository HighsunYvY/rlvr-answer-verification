"""Compatibility for verifierlab.experiment."""
import sys

from verifierlab.execution import experiment

sys.modules[__name__] = experiment
