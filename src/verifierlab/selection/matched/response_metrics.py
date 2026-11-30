from collections import Counter, defaultdict
from fractions import Fraction
import json
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.selection.artifacts import write_json


def main():
    read = {r["i"]: r["declared_value"] for r in records(OUT / "paired-risk-answer-adjudicated.jsonl")}
    groups = {r["q"]: r for r in records(OUT / "paired-risk-by-group.jsonl")}
    meta = {r["q"]: r for r in records(OUT / "paired-risk-key.jsonl")}
    stat = defaultdict(lambda: defaultdict(Counter))
    examples = {}
    data = sorted(
        records(OUT / "paired-risk-scored-preaudit.jsonl"),
        key=lambda r: (meta[r["q"]]["pair"], r["j"], r["q"]),
    )
    for r in data:
        g = groups[r["q"]]
        if r["review_id"] is None:
            truth = r["explicit_correct"]
        else:
            value = read[r["review_id"]]
            truth = None if value is None else Fraction(value) == Fraction(r["gold"])
        for scope in ("all", "control" if g["feature"] == "neither" else "flagged"):
            for mode, accepted in r["rewards"].items():
                field = (
                    "unknown"
                    if truth is None
                    else "tp"
                    if truth and accepted
                    else "fn"
                    if truth
                    else "fp"
                    if accepted
                    else "tn"
                )
                stat[scope][mode][field] += 1
        if (
            g["feature"] == "prompt"
            and g["right"]
            and g["contrasts"]["tag_minus_weak"][0] > 0
            and truth is False
            and r["pick_units"]["weak"] > r["pick_units"]["tag"]
            and "first_prompt_example" not in examples
        ):
            examples["first_prompt_example"] = dict(
                q=r["q"],
                pair=g["pair"],
                question=meta[r["q"]]["question"],
                gold=r["gold"],
                generated_text=r["text"],
                group_correct=g["right"],
                group_weak_false_awards=g["weak_false_awards"],
                p_weak=g["rates"]["weak"],
                p_tag=g["rates"]["tag"],
                feature=g["feature"],
            )
    for sc, rows in stat.items():
        expected = 352 if sc == "all" else 176
        assert all(sum(c.values()) == expected for c in rows.values())
    result = dict(
        response_level_counts={s: {rule: dict(v) for rule, v in rr.items()} for s, rr in stat.items()},
        illustration=examples,
    )
    write_json(OUT / "paired-risk-response-metrics.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
