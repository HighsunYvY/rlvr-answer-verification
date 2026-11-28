"""Surface-format sensitivity of Math-Verify on old, single-tag validation responses.

Serializations exist in memory only; the underlying response and diagnostic label stay
fixed. Label originates from the original unambiguous final answer tag. This probe
concerns input conventions. Removing the tag may change the semantic commitment, so
no-strip results are not compared to body-only claims as if they were gold truth.
"""

from collections import Counter
import json
from math_verify import parse, verify
from public_grader import development_items
from number_controls import OUT, verifier


def main():
    saved = {}
    cases = []
    for name, k, g, text, correct in development_items():
        if correct is None or not verifier.format_compliant(text):
            continue
        body, tag = text.rsplit("<answer>", 1)
        final = tag.partition("</answer>")[0].strip()
        reference = r"$\boxed{" + g + "}$"
        gold = saved.setdefault(g, None)
        if gold is None:
            saved[g] = gold = parse(reference)
        scalar = verifier.normalize_number(final)
        assert (scalar == verifier.normalize_number(g)) == correct
        variants = {
            "original": text,
            "boxed_terminal": body + r" $\boxed{" + final + "}$",
            "plain_terminal": body + "\n" + final,
        }
        out = {}
        for v, t in variants.items():
            pred = parse(t)
            out[v] = bool(verify(gold, pred)) if pred else False
        cases.append(dict(arm=name, id=k, right=correct, **out))
    result = {}
    for v in ("original", "boxed_terminal", "plain_terminal"):
        stats = Counter()
        for r in cases:
            stats["right" if r["right"] else "wrong"] += 1
            stats["false_negative"] += r["right"] and not r[v]
            stats["false_positive"] += (not r["right"]) and r[v]
            stats["changed_vs_original"] += r[v] != r["original"]
        result[v] = dict(stats)
    print(json.dumps(result))
    with (OUT / "surface-control.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
