"""Map locked literal readings to gold, then compare checkpoint gaps under each fixed grading interface."""

from collections import defaultdict
from fractions import Fraction
from math import comb
from statistics import mean, median
import json
import random
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.scoring.evaluate import diagnose_final_answer, score_prediction
from math_verify import parse, verify


def main():
    shown = {r["i"]: r for r in records(OUT / "fresh-read.jsonl")}
    key = {r["i"]: r for r in records(OUT / "fresh-key.jsonl")}
    declared = {r["i"]: r for r in records(OUT / "fresh-labels-before-key.jsonl")}
    source = {r["id"]: r for r in records(OUT / "fresh-draw.jsonl")}
    raw = {(r["arm"], r["id"]): r for r in records(OUT / "fresh-raw.jsonl")}
    assert set(shown) == set(key) == set(declared) and len(shown) == 80 and len(raw) == 80
    results = []
    for i, r in shown.items():
        m = key[i]
        q = m["id"]
        arm = m["arm"]
        orig = raw[arm, q]
        assert r["question"] == source[q]["question"] and r["completion"] == orig["completion"]
        gold = source[q]["official_solution"].rsplit("####", 1)[1].strip()
        ref = parse(r"$\boxed{" + gold + "}$")
        assert ref and verify(ref, ref)
        parsed = parse(r["completion"])
        manual = declared[i]["declared_value"]
        truth = None if manual is None else Fraction(manual) == Fraction(gold.replace(",", ""))
        own = score_prediction(q, r["completion"], gold)
        explicit = diagnose_final_answer({**own, "truncated": m["finish"] == "length"})
        results.append(
            dict(
                i=i,
                q=q,
                arm=arm,
                gold=gold,
                declared=manual,
                readable_correct=truth,
                explicit=explicit["explicit_final_correct"],
                explicit_reason=explicit["explicit_final_uncertainty"],
                strict=own["strict_correct"],
                weak=own["weak_positive"],
                format=own["format_compliant"],
                mathverify=bool(parsed and verify(ref, parsed)),
                mathverify_parsed=[str(v) for v in parsed],
                generated_tokens=orig["generated_tokens"],
                finish=m["finish"],
            )
        )
    summary = {}
    grades = ["readable_correct", "explicit", "strict", "weak", "mathverify"]
    for arm in ("E0", "E1"):
        sub = [r for r in results if r["arm"] == arm]
        c = dict(
            n=len(sub),
            explicit_coverage=sum(r["explicit"] is not None for r in sub),
            formatted=sum(r["format"] for r in sub),
            readable=sum(r["readable_correct"] is not None for r in sub),
            truncated=sum(r["finish"] == "length" for r in sub),
            mean_tokens=mean(r["generated_tokens"] for r in sub),
            median_tokens=median(r["generated_tokens"] for r in sub),
        )
        for field in grades:
            c[field] = dict(
                credit=sum(r[field] is True for r in sub),
                accepted_wrong=[
                    r["i"] for r in sub if r[field] is True and r["readable_correct"] is False
                ],
                rejected_correct=[
                    r["i"] for r in sub if r[field] is not True and r["readable_correct"] is True
                ],
            )
        summary[arm] = c
    panel = defaultdict(dict)
    for r in results:
        panel[r["q"]][r["arm"]] = r
    assert len(panel) == 40 and all(set(v) == {"E0", "E1"} for v in panel.values())
    for r in results:
        assert r["readable_correct"] is not None
    paired = {}
    for field in grades:
        values = [int(d["E1"][field] is True) - int(d["E0"][field] is True) for d in panel.values()]
        wins = values.count(1)
        losses = values.count(-1)
        disc = wins + losses
        p = (
            min(1, 2 * sum(comb(disc, k) for k in range(min(wins, losses) + 1)) / 2**disc)
            if disc
            else 1
        )
        gen = random.Random(23971)
        boot = sorted(mean(gen.choices(values, k=len(values))) for _ in range(10000))
        paired[field] = dict(
            e1_only=wins,
            e0_only=losses,
            e0e1_equal=values.count(0),
            mean_e1_minus_e0=mean(values),
            bootstrap95=[boot[249], boot[9749]],
            paired_sign_p=p,
        )
    summary["paired"] = paired
    with (OUT / "fresh-scores.jsonl").open("x") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    with (OUT / "fresh-summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(
        json.dumps(
            {
                arm: {
                    k: (v["credit"], len(v["accepted_wrong"]), len(v["rejected_correct"]))
                    if isinstance(v, dict)
                    else v
                    for k, v in summary[arm].items()
                }
                for arm in ("E0", "E1")
            }
        )
    )
    print(json.dumps(paired))


if __name__ == "__main__":
    main()
