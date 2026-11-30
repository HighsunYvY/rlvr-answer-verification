"""Build the same exact numeric reference for external Math-Verify scoring in E6a and E6b."""

from fractions import Fraction
from math_verify import parse, verify

from verifierlab.scoring.verifier import normalize_number


def ref_number(s):
    z = normalize_number(s)
    return str(z) if z is not None else None


def math_ref(s, cache):
    f = Fraction(s)
    key = str(f)
    if key not in cache:
        expr = (
            str(f.numerator)
            if f.denominator == 1
            else r"\frac{" + str(f.numerator) + "}{" + str(f.denominator) + "}"
        )
        parsed = parse(r"$\boxed{" + expr + "}$")
        assert parsed and verify(parsed, parsed)
        cache[key] = parsed
    return cache[key]
