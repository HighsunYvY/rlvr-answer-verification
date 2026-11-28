"""Sensitivity to repeated prompts and common reference values in the validation set."""

from collections import Counter, defaultdict
from statistics import mean
import json
from number_controls import OUT, RUN, records, verifier


def cname(gold):
    return str(verifier.normalize_number(gold))


def main():
    validation = {
        r["sample_id"]: cname(r["ground_truth"])
        for r in records(RUN / "preparation/data/validation.jsonl")
    }
    d = json.loads((OUT / "development-strata.json").read_text())
    data = list(records(OUT / "development-by-question.jsonl"))
    result = {}
    for phase, arm, step in (("initial", "e3", 0), ("strict", "e2", 300), ("weak", "e3", 300)):
        items = defaultdict(Counter)
        flags = {}
        for r in data:
            if r["step"] != step or r["arm"] != arm:
                continue
            flags[r["q"]] = r["feature"]
            items[r["q"]].update({k: r[k] for k in ("all", "wrong", "correct", "weakpos", "fp")})
        assert len(items) == 128 and all(v["all"] == 12 for v in items.values())
        candidate = {q for q in items if flags[q] in ("prompt", "earlier_rhs")}
        unknown = {q for q in items if flags[q] == "unknown_reference"}
        flagged = sum((items[q] for q in candidate), Counter())
        total = sum(items.values(), Counter())

        def coverage(drop):
            return (flagged["fp"] - items[drop]["fp"] * int(drop in candidate)) / (
                total["fp"] - items[drop]["fp"]
            )

        leave_one = [coverage(q) for q in items]
        sameg = []
        for q in sorted(candidate):
            target = items[q]
            matches = {
                k: v
                for k, v in items.items()
                if k not in candidate | unknown and validation[k] == validation[q]
            }
            if not matches:
                continue
            control = sum(matches.values(), Counter())
            sameg.append(
                dict(
                    q=q,
                    g=validation[q],
                    f=flags[q],
                    n_controls=len(matches),
                    target_fp=target["fp"],
                    target_wrong=target["wrong"],
                    control_fp=control["fp"],
                    control_wrong=control["wrong"],
                    obs_per_output=target["fp"] / target["all"],
                    control_per_output=control["fp"] / control["all"],
                )
            )
        supported = [a for a in sameg if a["target_wrong"] and a["control_wrong"]]
        print(
            phase,
            "flagged",
            len(candidate),
            dict(flagged),
            "all",
            dict(total),
            "positive flagged and top influence",
            sum(items[q]["fp"] > 0 for q in candidate),
            max(items[q]["fp"] for q in candidate),
            "drop_one_range",
            min(leave_one),
            max(leave_one),
        )
        print(
            "same gold comparisons all",
            len(sameg),
            mean(a["obs_per_output"] for a in sameg),
            mean(a["control_per_output"] for a in sameg),
        )
        print(
            "same gold, observed wrong in both",
            len(supported),
            mean(a["target_fp"] / a["target_wrong"] for a in supported) if supported else None,
            mean(a["control_fp"] / a["control_wrong"] for a in supported) if supported else None,
        )
        result[phase] = dict(
            flagged=dict(flagged),
            total=dict(total),
            n_flagged=len(candidate),
            flagged_w_fp=sum(items[q]["fp"] > 0 for q in candidate),
            largest_question_fp=max(items[q]["fp"] for q in candidate),
            leave_one_q_coverage=[min(leave_one), max(leave_one)],
            same_gold=sameg,
        )
    for arm in ("e2", "e3"):
        total, flagged = Counter(), Counter()
        for seed in (42, 43, 44):
            for flag, r in d["training"][f"{arm}-{seed}"].items():
                total.update(r)
                if flag in ("prompt", "earlier_rhs"):
                    flagged.update(r)
        print("training", arm, "flagged", dict(flagged), "all", dict(total))
        result["training_" + arm] = dict(flagged=dict(flagged), total=dict(total))
    with (OUT / "strata-sensitivity.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
