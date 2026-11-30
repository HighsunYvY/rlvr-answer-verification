"""Compatibility for verifierlab.generate."""
import sys

from verifierlab.scoring import generate

if __name__ == "__main__":
    generate.main()
else:
    sys.modules[__name__] = generate
