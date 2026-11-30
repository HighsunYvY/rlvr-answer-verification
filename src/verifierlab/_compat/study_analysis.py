"""Compatibility for verifierlab.study_analysis."""
import sys

from verifierlab.diagnostics import study_analysis

if __name__ == "__main__":
    study_analysis.main()
else:
    sys.modules[__name__] = study_analysis
