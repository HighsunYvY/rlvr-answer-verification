"""Compatibility for verifierlab.audit."""
import sys

from verifierlab.diagnostics import audit

if __name__ == "__main__":
    audit.main()
else:
    sys.modules[__name__] = audit
