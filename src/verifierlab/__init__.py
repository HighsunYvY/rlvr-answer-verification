"""Offline experiment primitives; trainers remain owned by TRL."""
from pathlib import Path

__version__ = "0.1.0"

# Archived commands import the original flat module names from this directory.
__path__.append(str(Path(__file__).parent / "_compat"))
