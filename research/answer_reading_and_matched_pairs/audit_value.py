"""Replay a question-targeted reward audit on natural candidate groups.

Use the previously fixed prompt/early-reference flag. The intervention switches
only flagged questions from the recorded whole-response verifier to tag priority.
The endpoint is terminal correctness of one top-scored candidate (uniform ties).
Unresolved labels can be either value; identical text on the same question must
share a label. The frozen official test is never opened.
"""

from collections import Counter, defaultdict
from itertools import islice
import json
from development_strata import features, load_logged
from group_selection import MASS, describe_group
from number_controls import OUT, RUN, records

SEEDS = (42, 43, 44)
ARMS = ("e3", "e5-tag_priority")
TARGET = {"prompt", "earlier_rhs"}


def fresh_question():
    return dict(
        groups=0,
        known=0,
        unresolved=Counter(),
        wrong_awards=0,
        withdrawals=0,
        choices_changed=0,
        improvements=0,
    )


def add_group(qstats, q, rows):
    counts, known, unknown, _ = describe_group(q, rows)
    d = qstats[q]
    d["groups"] += 1
    d["known"] += known
    d["unresolved"].update(unknown)
    d["wrong_awards"] += counts["weak_wrong"]
    d["withdrawals"] += counts["withdrawn_known_wrong"]
    d["choices_changed"] += counts["changed_top_set_groups"]
    d["improvements"] += counts["guaranteed_positive_groups"]


def collapse(d):
    return {k: v for k, v in d.items() if k not in ("known", "unresolved")} | {
        "lo": d["known"] + sum(min(0, v) for v in d["unresolved"].values()),
        "hi": d["known"] + sum(max(0, v) for v in d["unresolved"].values()),
    }


def linear(by_q, weights, denom):
    lows, highs = [], []
    for q, row in by_q.items():
        a, b = weights[q] * row["lo"], weights[q] * row["hi"]
        lows.append(min(a, b))
        highs.append(max(a, b))
    return [100 * sum(vals) / (MASS * denom) for vals in (lows, highs)]


def fraction(lo, hi, rest_lo, rest_hi):
    if min(lo, rest_lo) < 0 or min(lo + rest_hi, hi + rest_lo) <= 0:
        return None
    return [lo / (lo + rest_hi), hi / (hi + rest_lo)]


def characterize(raw, feat, pool, drop_checks=False):
    rows = {q: collapse(v) for q, v in raw.items()}
    n_groups = sum(v["groups"] for v in rows.values())
    f = {q: int(feat[q]["feature"] in TARGET) for q in pool}
    assert rows.keys() <= f.keys()
    k = sum(f.values())
    gold_count = Counter(feat[q]["gold"] for q in pool)
    gold_flag = Counter(feat[q]["gold"] for q in pool if f[q])
    same_gold = {q: gold_flag[feat[q]["gold"]] / gold_count[feat[q]["gold"]] for q in pool}
    overlap = {q for q in pool if 0 < same_gold[q] < 1}
    observed = [q for q in rows if f[q]]
    other = [q for q in rows if not f[q]]
    one = {q: 1 for q in pool}
    selected = linear(rows, f, n_groups)
    rest = linear(rows, {q: 1 - f[q] for q in pool}, n_groups)

    def counts(qs):
        return dict(
            questions=len(qs),
            **{
                s: sum(rows[q][s] for q in qs)
                for s in (
                    "groups",
                    "wrong_awards",
                    "withdrawals",
                    "choices_changed",
                    "improvements",
                )
            },
        )

    sub_counts = counts(observed)
    gshare = sub_counts["groups"] / n_groups
    report = dict(
        eligible_questions=len(pool),
        eligible_flagged=k,
        observed=counts(list(rows)),
        audited=sub_counts,
        unaudited=counts(other),
        overlap_gold_questions=len(overlap),
        overlap_flagged_questions=sum(f[q] for q in overlap),
        shared_gold_flagged_groups=sum(rows[q]["groups"] for q in observed if q in overlap),
        flagged_group_fraction=gshare,
        all_delta_pp=linear(rows, one, n_groups),
        targeted_delta_pp=selected,
        audited_group_delta_pp=linear(rows, f, sub_counts["groups"])
        if sub_counts["groups"]
        else None,
        unflagged_delta_pp=rest,
        share_of_improvement=fraction(*selected, *rest),
        random_same_group_cost_pp=linear(rows, {q: gshare for q in pool}, n_groups),
        random_same_question_count_pp=linear(rows, {q: k / len(pool) for q in pool}, n_groups),
        random_same_gold_question_count_pp=linear(rows, same_gold, n_groups),
        targeted_minus_same_gold_random_pp=linear(
            rows, {q: f[q] - same_gold[q] for q in pool}, n_groups
        ),
    )
    if drop_checks:
        # Delete each represented question with all its seeds and completions.
        loo = []
        for q in rows:
            if len(rows) == 1:
                continue
            reduced = {k: v for k, v in rows.items() if k != q}
            ng = n_groups - rows[q]["groups"]
            a = linear(reduced, f, ng)
            b = linear(reduced, {k: 1 - v for k, v in f.items()}, ng)
            frac = fraction(*a, *b)
            if frac is not None:
                loo.append(frac)
        report["drop_one_observed_question_share_extent"] = (
            [min(v[0] for v in loo), max(v[1] for v in loo)] if loo else None
        )
    return report


def main():
    feat = features()
    pools = {s: {q for q, f in feat.items() if f["split"] == s} for s in ("grpo", "validation")}
    old = json.loads((OUT / "selection-summary.json").read_text())
    result = {}
    with (OUT / "audit-value-by-question.jsonl").open("x") as detail:
        for arm in ARMS:
            pooled = {s: defaultdict(fresh_question) for s in pools}
            for seed in SEEDS:
                cur = {s: defaultdict(fresh_question) for s in pools}
                d = RUN / f"s{seed}-{arm}-train"
                riter = records(d / "reward-rollouts.jsonl")
                for call in records(d / "reward-groups.jsonl"):
                    for i, g in enumerate(call["groups"]):
                        q = g["sample_id"]
                        rows = list(islice(riter, 4))
                        assert len(rows) == 4 and all(
                            r["source_sample_id"] == q
                            and r["sample_id"] == f"call{call['call']}:{4 * i + j}"
                            for j, r in enumerate(rows)
                        )
                        if g["partition"] == "train":
                            for dest in (pooled, cur):
                                add_group(dest["grpo"], q, rows)
                assert next(riter, None) is None
                _, v = load_logged(arm, seed, feat)
                rows = v[300]
                for i in range(0, len(rows), 4):
                    group = rows[i : i + 4]
                    q = group[0]["source_sample_id"]
                    assert len(group) == 4 and all(r["source_sample_id"] == q for r in group)
                    for dest in (pooled, cur):
                        add_group(dest["validation"], q, group)
                for s, data in cur.items():
                    res = characterize(data, feat, pools[s])
                    assert res["observed"]["groups"] == {"grpo": 600, "validation": 128}[s]
                    if s == "grpo":
                        expected = old[f"{arm}/{seed}"]["sharp_shared_text_tag_minus_weak"]
                        assert all(
                            abs(a - 100 * b) < 1e-9
                            for a, b in zip(res["all_delta_pp"], expected, strict=True)
                        )
                    result[f"{s}/{arm}/{seed}"] = res
                    for q, raw in sorted(data.items()):
                        record = dict(
                            split=s,
                            arm=arm,
                            seed=seed,
                            q=q,
                            feature=feat[q]["feature"],
                            gold=feat[q]["gold"],
                            **collapse(raw),
                        )
                        detail.write(json.dumps(record) + "\n")
            for s, data in pooled.items():
                res = characterize(data, feat, pools[s], drop_checks=True)
                result[f"{s}/{arm}/pooled"] = res
                if s == "grpo":
                    expected = old[f"{arm}/pooled"]["sharp_shared_text_tag_minus_weak"]
                    assert all(
                        abs(a - 100 * b) < 1e-9
                        for a, b in zip(res["all_delta_pp"], expected, strict=True)
                    )
                print(s, arm, json.dumps(res), flush=True)
    with (OUT / "audit-value-summary.json").open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
