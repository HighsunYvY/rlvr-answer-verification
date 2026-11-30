"""Compatibility for verifierlab.snapshots."""
import sys

from verifierlab.inputs import snapshots

if __name__ == "__main__":
    snapshots.main()
else:
    sys.modules[__name__] = snapshots
