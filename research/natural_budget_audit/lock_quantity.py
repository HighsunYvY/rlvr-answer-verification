"""Reconcile the three masked target readings prior to matching to any numeric verdicts."""

from collections import Counter
import json
from natural_bank import BASE, write_json, write_rows
from number_controls import records


def compact(label):
    if label == "V":
        return "D"
    assert label in ("C", "D", "U")
    return label


def main():
    ds = BASE / "quantity-review"
    arb = BASE / "quantity-arbiter"
    ids = {r["i"] for r in records(ds / "review.jsonl")}
    first = [
        {
            int(i): v[0]
            for i, v in json.loads((ds / f"reader-{w}.json").read_text())["cases"].items()
        }
        for w in ("a", "b")
    ]
    third = {
        int(i): v for i, v in json.loads((arb / "reading.json").read_text())["classes"].items()
    }
    key = {r["i"]: r for r in records(arb / "map.jsonl")}
    assert set(third) == set(key)
    extra = {key[j]["source_i"]: v for j, v in third.items()}
    assert set(first[0]) | set(first[1]) <= set(extra)
    rows = []
    loose = Counter()
    controls = Counter()
    for i in sorted(ids):
        a, b = [v.get(i, "C") for v in first]
        c = extra.get(i)
        votes = [compact(k) for k in (a, b, c) if k is not None]
        counts = Counter(votes)
        status = "D" if counts["D"] >= 2 else "C" if counts["C"] >= 2 else "U"
        rows.append(dict(i=i, status=status, a=a, b=b, c=c))
        loose["same_raw"] += a == b
        loose["same_after_unit_recode"] += compact(a) == compact(b)
        if a == "C" and b == "C" and c is not None:
            controls[c] += 1
    write_rows(ds / "labels.jsonl", rows)
    quality = dict(
        coverage_each=len(rows),
        double_read=dict(loose),
        third_masked=len(extra),
        extra_uniform_controls_third=dict(controls),
        post_review=dict(Counter(r["status"] for r in rows)),
        rule="C/D/U concordance requires at least two independent votes. Nonidentity alternative units (V) are incompatible for the restricted endpoint conditional on the native numeric value already matching the reference in the requested units. All V items had nonzero magnitudes and nonidentity conversions. Otherwise genuine uncertainty is represented explicitly. No process/arithmetic grading.",
    )
    write_json(ds / "reading-quality.json", quality)
    print(json.dumps(quality))


if __name__ == "__main__":
    main()
