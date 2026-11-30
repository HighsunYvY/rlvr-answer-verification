"""Compatibility for verifierlab.preflight."""
import sys

from verifierlab.execution import preflight

if __name__ == "__main__":
    raise SystemExit(preflight.main())
else:
    sys.modules[__name__] = preflight
