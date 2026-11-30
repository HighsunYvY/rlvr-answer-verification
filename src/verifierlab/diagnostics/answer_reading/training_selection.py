"""Direct same-candidate selection analysis under recorded weak and final-tag-priority reward rules."""

from collections import Counter
from itertools import islice
from math import isclose
import json
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, RUN, records
from verifierlab.scoring.evaluate import diagnose_final_answer
from verifierlab.learning.repair_policy import tag_priority_accuracy_reward
from verifierlab.learning.rewards import weak_shuffle_pools

MASS = 144  # divisible by both winner count (1-4) and each eligible block size (1-4).


def equal_top(scores):
    top = max(scores)
    n = scores.count(top)
    return [MASS // n if s == top else 0 for s in scores]


def interval(labels, weights):
    known = sum(w for w, y in zip(weights, labels, strict=True) if y is True)
    unknown = [w for w, y in zip(weights, labels, strict=True) if y is None]
    return known + sum(min(0, w) for w in unknown), known + sum(max(0, w) for w in unknown)


def describe_group(q, rows):
    y = [diagnose_final_answer(r)["explicit_final_correct"] for r in rows]
    weak = [int(r["weak_accuracy_reward"]) for r in rows]
    pri = [int(tag_priority_accuracy_reward(r)) for r in rows]
    fmt = [int(r["format_reward"]) for r in rows]
    assert all(v in (0, 1) for v in weak + pri + fmt)
    weakp = equal_top([5 * a + f for a, f in zip(weak, fmt, strict=True)])
    prip = equal_top([5 * a + f for a, f in zip(pri, fmt, strict=True)])
    d = [b - a for a, b in zip(weakp, prip, strict=True)]
    base = interval(y, [MASS // 4] * 4)
    delta = interval(y, d)
    scope = (
        "partial"
        if None in y
        else "mixed"
        if True in y and False in y
        else "all_right"
        if True in y
        else "all_wrong"
    )
    wrong_removed = sum(
        w == 1 and p == 0 and truth is False for w, p, truth in zip(weak, pri, y, strict=True)
    )
    c = Counter(
        groups=1,
        complete=(None not in y),
        members=4,
        readable_right=y.count(True),
        readable_wrong=y.count(False),
        unknown=y.count(None),
        weak_wrong=sum(v == 1 and a is False for v, a in zip(weak, y, strict=True)),
        withdrawn_known_wrong=wrong_removed,
        changed_award_groups=weak != pri,
        changed_top_set_groups=weakp != prip,
        guaranteed_positive_groups=delta[0] > 0,
        guaranteed_negative_groups=delta[1] < 0,
        exactly_zero_groups=delta == (0, 0),
        indeterminate_gain_groups=delta[0] != delta[1],
        weak_probability_lower=interval(y, weakp)[0],
        weak_probability_upper=interval(y, weakp)[1],
        tag_probability_lower=interval(y, prip)[0],
        tag_probability_upper=interval(y, prip)[1],
        uniform_probability_lower=base[0],
        uniform_probability_upper=base[1],
        delta_lower_sum=delta[0],
        delta_upper_sum=delta[1],
        oracle_lower=MASS * int(True in y),
        oracle_upper=MASS * int(True in y or None in y),
    )
    c["withdrawn_wrong_in_" + scope] = wrong_removed
    c["with_withdrawal_groups_" + scope] = wrong_removed > 0
    c["scope_" + scope] = 1
    c["within_mixed_comparable_pairs"] = y.count(True) * y.count(False)
    # Direct ordering for final-correct vs final-wrong pairs under weak/format.
    for a, truth in enumerate(y):
        if truth is not True:
            continue
        for b, other in enumerate(y):
            if other is not False:
                continue
            v = 5 * (weak[a] - weak[b]) + fmt[a] - fmt[b]
            c["weak_pair_" + ("right_above" if v > 0 else "tied" if v == 0 else "wrong_above")] += 1
    # The global maximum and its multiplicity are fixed in E4. Every index
    # in a strict-failure/format block shares its original total top-pick mass.
    shuffled = weakp.copy()
    for block in weak_shuffle_pools(rows):
        block_total = sum(weakp[j] for j in block)
        assert block_total % len(block) == 0
        for j in block:
            shuffled[j] = block_total // len(block)
    assert sum(shuffled) == MASS
    e4diff = interval(y, [s - w for s, w in zip(shuffled, weakp, strict=True)])
    c["shuffle_minus_weak_lower_sum"] = e4diff[0]
    c["shuffle_minus_weak_upper_sum"] = e4diff[1]
    c["shuffle_top_mass_changes_groups"] = shuffled != weakp
    c["shuffle_exactly_no_correctness_change_groups"] = e4diff == (0, 0)
    if None not in y and all(
        not truth or r["strict_correct"] for truth, r in zip(y, rows, strict=True)
    ):
        assert e4diff == (0, 0)
        c["shuffle_predicted_invariant_group"] = 1
    known = sum(weight for weight, label in zip(d, y, strict=True) if label is True)
    unknown = Counter()
    for r, w, label in zip(rows, d, y, strict=True):
        if label is None:
            unknown[q, r["completion"]] += w
    return (
        c,
        known,
        unknown,
        dict(
            scope=scope,
            right=y.count(True),
            wrong=y.count(False),
            unknown=y.count(None),
            weak_wrong=c["weak_wrong"],
            withdrawn_wrong=wrong_removed,
            weak_pick_units=interval(y, weakp),
            tag_pick_units=interval(y, prip),
            tag_minus_weak_units=delta,
            shuffle_minus_weak_units=e4diff,
        ),
    )


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    all_output = {}
    with (OUT / "selection-groups.jsonl").open("x") as details:
        for arm in ("e3", "e5-tag_priority"):
            ac = Counter()
            ak = 0
            au = Counter()
            for seed in (42, 43, 44):
                d = RUN / f"s{seed}-{arm}-train"
                rep = json.loads((d / "run.json").read_text())
                audit = json.loads((RUN / f"s{seed}-{arm}-training-audit/metrics.json").read_text())
                assert rep["status"] == "passed" and not audit.get("segments")
                scores = records(d / "reward-rollouts.jsonl")
                c = Counter()
                known = 0
                unknown = Counter()
                for call in records(d / "reward-groups.jsonl"):
                    for gi, g in enumerate(call["groups"]):
                        rows = list(islice(scores, 4))
                        q = g["sample_id"]
                        assert len(rows) == 4 and all(
                            r["source_sample_id"] == q
                            and r["sample_id"] == f"call{call['call']}:{gi * 4 + j}"
                            for j, r in enumerate(rows)
                        )
                        if g["partition"] != "train":
                            continue
                        applied = [
                            r["weak_accuracy_reward"]
                            if arm == "e3"
                            else tag_priority_accuracy_reward(r)
                            for r in rows
                        ]
                        assert all(
                            isclose(a + 0.2 * r["format_reward"], w)
                            for a, r, w in zip(
                                applied, rows, g["selected_total_rewards"], strict=True
                            )
                        )
                        part, k, u, compact = describe_group(q, rows)
                        c.update(part)
                        known += k
                        unknown.update(u)
                        details.write(
                            json.dumps(
                                dict(arm=arm, seed=seed, q=q, call=call["call"], gi=gi, **compact)
                            )
                            + "\n"
                        )
                assert (
                    next(scores, None) is None
                    and c["groups"] == 600
                    and c["weak_wrong"] == audit["training"]["weak_rewarded_wrong"]
                )
                assert c["members"] == audit["training"]["completions"]
                if arm == "e5-tag_priority":
                    assert (
                        c["withdrawn_known_wrong"]
                        == audit["training"]["weak_wrong_awards_withdrawn"]
                    )
                if c["within_mixed_comparable_pairs"] != sum(
                    c[k]
                    for k in ("weak_pair_right_above", "weak_pair_tied", "weak_pair_wrong_above")
                ):
                    raise ValueError("pair count")
                all_output[f"{arm}/{seed}"] = summary(c, known, unknown)
                ac.update(c)
                ak += known
                au.update(unknown)
            all_output[f"{arm}/pooled"] = summary(ac, ak, au)
    with (OUT / "selection-summary.json").open("x") as f:
        json.dump(all_output, f, indent=2)
    print(json.dumps({k: v for k, v in all_output.items() if k.endswith("pooled")}))


def summary(c, known, unknown):
    den = MASS * c["groups"]
    d = [(known + sum(fn(0, w) for w in unknown.values())) / den for fn in (min, max)]
    assert c["delta_lower_sum"] / den - 1e-12 <= d[0] <= d[1] <= c["delta_upper_sum"] / den + 1e-12
    rates = {
        field: [c[field + "_lower"] / den, c[field + "_upper"] / den]
        for field in ("weak_probability", "tag_probability", "uniform_probability", "oracle")
    }
    return dict(
        units_per_group=MASS,
        counts=dict(c),
        rates=rates,
        sharp_shared_text_tag_minus_weak=d,
        conservative_expected_shuffle_minus_weak=[
            c["shuffle_minus_weak_lower_sum"] / den,
            c["shuffle_minus_weak_upper_sum"] / den,
        ],
    )


if __name__ == "__main__":
    run()
