"""Blind review of which quantity or unit each candidate actually declares."""

from collections import Counter
from fractions import Fraction
import json
import random

from verifierlab.inputs.archive_paths import NATURAL_WORK as BASE, records
from verifierlab.selection.artifacts import write_json, write_rows


def prepare():
    ds = BASE / "archive"
    dest = BASE / "quantity-review"
    dest.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        status="Exploratory follow-up after the numeric endpoint and after two blind readers noted an explicitly wrong quantity/unit. Does not change the primary endpoint or gate.",
        scope="Census of the historical bank's numerically successful responses, plus a random masked sample of up to 80 numerically unsuccessful distinct responses as decoys. The decoys are not a complete survey of alternate-unit correct answers. All appearances of identical question/text share a reading.",
        reference="Two independent readers see only the question and full response in shuffled order. They do not see official answers, numeric-success flags, model grader verdicts or each other's labels. Mark a definite target error only for a final numeric claim explicitly bound to a different entity, unit, population, time span, direction or requested quantity. The closing tag can inherit the clearly asserted referent of the immediately preceding conclusion. Do not grade reasoning/arithmetic, subject matter plausibility or ordinary untyped final numbers. Uncertain object bindings are reported separately; only clear differences require primary adjudication. Equivalent units and zero conversions are handled separately.",
        analysis="Apply additional exclusions among originally numerically successful responses with definite target errors under the blinded review. Quantify false awards, four-answer selection and budget policies under this sensitivity endpoint. Numeric-wrong responses remain unsuccessful; do not claim exhaustive process correctness. Report the relation to pre-generation flags descriptively. No new generation is authorized by this secondary analysis alone.",
    )
    write_json(dest / "protocol.json", protocol)
    meta = {r["q"]: r for r in records(ds / "questions.jsonl")}
    text = {(r["q"], r["j"]): r["text"] for r in records(ds / "answers.jsonl")}
    labels = {r["i"]: r["declared"] for r in records(ds / "adjudicated.jsonl")}
    groups = {}
    for r in records(ds / "scores.jsonl"):
        val = labels[r["read_id"]] if r["read_id"] is not None else r["literal"]
        right = val not in ("?", "NA") and Fraction(val) == Fraction(meta[r["q"]]["gold"])
        k = (r["q"], text[r["q"], r["j"]])
        if k not in groups:
            groups[k] = dict(right=right, members=[])
        assert groups[k]["right"] == right
        groups[k]["members"].append(r["j"])
    positives = sorted(k for k, v in groups.items() if v["right"])
    negatives = sorted(k for k, v in groups.items() if not v["right"])
    rng = random.Random(2026112819)
    chosen = positives + rng.sample(negatives, min(80, len(negatives)))
    rng.shuffle(chosen)
    rows = []
    key = []
    for i, (q, t) in enumerate(chosen, 1):
        rows.append(dict(i=i, question=meta[q]["question"], completion=t))
        key.append(dict(i=i, q=q, **groups[q, t]))
    write_rows(dest / "review.jsonl", rows)
    write_rows(dest / "key.jsonl", key)
    print(
        json.dumps(
            dict(
                masked_distinct=len(rows),
                numeric_successful_distinct=len(positives),
                decoys=len(rows) - len(positives),
            )
        )
    )


def arbitrate():
    name = "quantity-review"
    src = BASE / name
    public = {r["i"]: r for r in records(src / "review.jsonl")}
    candidates = set()
    for who in ("a", "b"):
        d = json.loads((src / f"reader-{who}.json").read_text())
        assert d["coverage"] == [1, len(public)]
        candidates.update(map(int, d["cases"]))
    other = sorted(set(public) - candidates)
    rng = random.Random(2026112823)
    ids = sorted(candidates) + rng.sample(other, min(24, len(other)))
    rng.shuffle(ids)
    dest = BASE / "quantity-arbiter"
    dest.mkdir(parents=True, exist_ok=True)
    write_rows(dest / "review.jsonl", [dict(public[i], i=j) for j, i in enumerate(ids, 1)])
    write_rows(
        dest / "map.jsonl",
        [dict(i=j, source_i=i, random_control=i not in candidates) for j, i in enumerate(ids, 1)],
    )
    print(json.dumps(dict(items=len(ids), extra_random_controls=len(ids) - len(candidates))))


def compact(label):
    if label == "V":
        return "D"
    assert label in ("C", "D", "U")
    return label


def lock():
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
