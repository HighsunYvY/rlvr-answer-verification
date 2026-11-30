"""Compare one predetermined LoRA scale with the two original levels on identical training-source problems."""

import json
from fractions import Fraction
from statistics import mean, median
from math_verify import parse, verify
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.scoring.evaluate import diagnose_final_answer, score_prediction


def load(name):
    return list(records(OUT / name))


def main():
    key = {r["i"]: r["id"] for r in load("midpoint-key.jsonl")}
    labels = {r["i"]: r["value"] for r in load("midpoint-readings-before-key.jsonl")}
    raw = {r["id"]: r for r in load("midpoint-raw.jsonl")}
    read = {r["i"]: r for r in load("midpoint-read.jsonl")}
    ref = {r["id"]: r for r in load("fresh-draw.jsonl")}
    assert set(key) == set(labels) == set(read) and len(raw) == len(key) == 40
    earlier = load("fresh-scores.jsonl")
    panel = {arm: {r["q"]: r for r in earlier if r["arm"] == arm} for arm in ("E0", "E1")}
    assert set(raw) == set(panel["E0"]) == set(panel["E1"])
    mid = {}
    pred = []
    for i, q in key.items():
        r = raw[q]
        assert r["completion"] == read[i]["completion"] and r["question"] == ref[q]["question"]
        gold = ref[q]["official_solution"].rsplit("####", 1)[1].strip()
        truth = Fraction(labels[i]) == Fraction(gold.replace(",", ""))
        auto = score_prediction(q, r["completion"], gold)
        explicit = diagnose_final_answer({**auto, "truncated": r["finish"] == "length"})
        public = parse(r["completion"])
        gv = parse(r"$\boxed{" + gold + r"}$")
        dv = parse(r"$\boxed{" + labels[i] + r"}$")
        assert gv and dv and verify(gv, gv) and verify(dv, dv)
        result = dict(
            i=i,
            q=q,
            gold=gold,
            declared=labels[i],
            readable_correct=truth,
            format=auto["format_compliant"],
            strict=auto["strict_correct"],
            explicit=explicit["explicit_final_correct"],
            weak=auto["weak_positive"],
            mathverify=bool(public and verify(gv, public)),
            public_parser_recovers_declared_value=bool(public and verify(dv, public)),
            generated_tokens=r["generated_tokens"],
        )
        pred.append(result)
        mid[q] = result
    panel["mid"] = mid
    scores = {}
    for arm, rows in panel.items():
        values = list(rows.values())
        scores[arm] = dict(
            n=len(rows),
            readable_correct=sum(r["readable_correct"] for r in values),
            formatted=sum(r["format"] for r in values),
            formatted_and_correct=sum(r["format"] and r["readable_correct"] for r in values),
            weak_awards_wrong=sum(r["weak"] and not r["readable_correct"] for r in values),
            explicit_awarded=sum(r["explicit"] is True for r in values),
            public_wrong_verdicts=sum(r["mathverify"] != r["readable_correct"] for r in values),
            mean_tokens=mean(r["generated_tokens"] for r in values),
            median_tokens=median(r["generated_tokens"] for r in values),
        )
    paired = {}
    for arm in ("E0", "E1"):
        paired[arm] = {}
        for m in ("format", "readable_correct", "strict"):
            d = [int(mid[q][m]) - int(panel[arm][q][m]) for q in raw]
            paired[arm][m] = dict(
                mid_only=d.count(1), end_only=d.count(-1), same=d.count(0), difference=mean(d)
            )
    summary = dict(
        scores=scores,
        mid_versus_endpoint=paired,
        mid_public_value_matches=sum(r["public_parser_recovers_declared_value"] for r in pred),
    )
    with (OUT / "midpoint-scores.jsonl").open("x") as f:
        for r in pred:
            f.write(json.dumps(r) + "\n")
    with (OUT / "midpoint-summary.json").open("x") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
