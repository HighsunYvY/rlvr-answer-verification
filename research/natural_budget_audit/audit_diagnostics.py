"""Check the primary ceiling against individual groups and quantify the positive-control contrasts."""

from collections import Counter, defaultdict
from fractions import Fraction
import json
import numpy as np
from audit_results import weights
from natural_bank import BASE, write_json
from number_controls import records


def main():
    ds = BASE / "archive"
    reports = json.loads((ds / "results.json").read_text())
    by = list(records(ds / "group-results.jsonl"))
    n = len(by)
    b = reports["budget"]
    c = {r["q"]: r for r in records(ds / "questions.jsonl")}
    labels = {r["i"]: r["declared"] for r in records(ds / "adjudicated.jsonl")}
    group = defaultdict(list)
    for row in records(ds / "scores.jsonl"):
        v = labels[row["read_id"]] if row["read_id"] else row["literal"]
        assert v != "?"
        right = v != "NA" and Fraction(v) == Fraction(c[row["q"]]["gold"])
        group[row["q"]].append((right, row["rewards"], row["format"], row["j"], v))
    hist = Counter()
    fn_groups = []
    refcheck = Counter()
    for q, rows in group.items():
        y = [r[0] for r in rows]
        hist[sum(y)] += 1
        for rule in ("mathverify", "last_line", "tag", "weak"):
            scores = [int(rw[rule]) * 5 + f for _, rw, f, _, _ in rows]
            winners = [z for z, s in zip(y, scores) if s == max(scores)]
            refcheck[rule] += sum(winners) / len(winners)
        misses = sum(y and not rw["mathverify"] for y, rw, *_ in rows)
        if misses:
            fn_groups.append(
                dict(
                    q=q,
                    feature=c[q]["feature"],
                    correct=sum(y),
                    also_accepted_correct=sum(y and rw["mathverify"] for y, rw, *_ in rows),
                    false_negatives=misses,
                )
            )
    for rule, val in refcheck.items():
        assert abs(val - reports["results"][rule]["by_group"]["all"]["sum"]["pre"][0]) < 1e-9
    ranks = dict(
        flag=np.array([int(z["feature"] in ("prompt", "earlier_rhs")) for z in by]),
        random=np.zeros(n, dtype=int),
    )

    def weak_delta(ix, field):
        vals = np.array([q["stats"]["weak"][field][0] for q in by])
        w = weights(ranks["flag"][ix], b) - weights(ranks["random"][ix], b)
        return (w * vals[ix]).sum(axis=1) * 100 / (n if field == "gain" else b)

    rng = np.random.default_rng(2026112817)
    ix = np.arange(n)[None, :]
    pack = {"gain": [], "fp": []}
    for _ in range(50):
        sample = rng.integers(n, size=(100, n))
        for f in pack:
            pack[f].extend(weak_delta(sample, f).tolist())
    ci = {
        f: dict(
            difference=float(weak_delta(ix, f)[0]),
            question_bootstrap95=np.quantile(a, [0.025, 0.975]).tolist(),
        )
        for f, a in pack.items()
    }
    res = dict(
        question_count_by_number_of_correct_answers=dict(hist),
        max_correct_selections=sum(v for k, v in hist.items() if k > 0),
        independently_recounted_expected_correct=dict(refcheck),
        mathverify_false_negative_groups=fn_groups,
        weak_flag_minus_random_positive_control=ci,
        positive_control_units="gain is pp across all questions; fp is extra false awards found per 100 audited groups",
        no_flagged_opportunity_one_sided95_upper_pp=reports[
            "zero_event_one_sided95_incidence_upper_pp_if_observed_zero"
        ],
    )
    write_json(ds / "checks.json", res)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
