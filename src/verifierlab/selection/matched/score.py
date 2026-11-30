"""Matched-pair primary analysis. Missing declarations, sampling error and measured costs stay separate."""

from collections import Counter, defaultdict
from fractions import Fraction
import json
import random
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from verifierlab.selection.artifacts import write_json, write_rows

RULES = ("weak", "tag", "last_line", "mathverify")
CONTRASTS = (("tag", "weak"), ("last_line", "weak"), ("mathverify", "weak"), ("tag", "last_line"))
# Units 12 are exactly divisible by every possible tie size from 1 through 4.
UNITS = 12


def linear(rows, coeff):
    known = sum(w for r, w in zip(rows, coeff, strict=True) if r["truth"] is True)
    unknown = Counter()
    for r, w in zip(rows, coeff, strict=True):
        if r["truth"] is None:
            unknown[r["text"]] += w
    return [(known + sum(fn(0, w) for w in unknown.values())) / UNITS for fn in (min, max)]


def plus(a, b):
    return [a[0] + b[0], a[1] + b[1]]


def times(v, k):
    return [min(v[0] * k, v[1] * k), max(v[0] * k, v[1] * k)]


def minus(a, b):
    return plus(a, times(b, -1))


def average(v):
    assert v
    return [sum(x[j] for x in v) / len(v) for j in (0, 1)]


def pct(interval):
    return [100 * x for x in interval]


def qtile(vals, p):
    data = sorted(vals)
    h = (len(data) - 1) * p
    lo = int(h)
    hi = min(lo + 1, len(data) - 1)
    return data[lo] + (h - lo) * (data[hi] - data[lo])


def group(rows, src):
    assert (
        len(rows) == 4
        and len({r["q"] for r in rows}) == 1
        and {r["j"] for r in rows} == set(range(4))
    )
    w = {k: [r["pick_units"][k] for r in rows] for k in RULES}
    assert all(sum(x) == UNITS for x in w.values())
    rates = {k: linear(rows, v) for k, v in w.items()}
    c = {
        b + "_minus_" + a: linear(rows, [y - x for x, y in zip(w[a], w[b], strict=True)])
        for b, a in CONTRASTS
    }
    state = [r["truth"] for r in rows]
    right = state.count(True)
    wrong = state.count(False)
    unread = state.count(None)
    fp = sum(r["truth"] is False and r["rewards"]["weak"] == 1 for r in rows)
    nvalid = sum(r["parsed_tag"] is not None for r in rows)
    disagree = sum(
        a["parsed_tag"] is not None
        and b["parsed_tag"] is not None
        and a["parsed_tag"] != b["parsed_tag"]
        for i, a in enumerate(rows)
        for b in rows[i + 1 :]
    )
    eligible = (
        unread == 0
        and len({r["format"] for r in rows}) == 1
        and all(r["rewards"]["tag"] == int(r["truth"]) for r in rows)
        and all(r["rewards"]["weak"] == 1 for r in rows if r["truth"])
    )
    predicted = fp / (right + fp) if eligible and right else 0 if eligible else None
    if eligible:
        assert all(abs(x - predicted) < 1e-12 for x in c["tag_minus_weak"])
    return dict(
        q=src["q"],
        pair=src["pair"],
        gold=src["gold"],
        feature=src["feature"],
        ops=src["n_calcs"],
        rates=rates,
        contrasts=c,
        right=right,
        wrong=wrong,
        unread=unread,
        weak_false_awards=fp,
        known_wrong_withdrawn=sum(
            r["truth"] is False and r["rewards"]["weak"] == 1 and r["rewards"]["tag"] == 0
            for r in rows
        ),
        valid_tags=nvalid,
        discordant_tag_pairs=disagree,
        ideal_binary_subgroup=eligible,
        predicted_gain=predicted,
    )


def describe(selected):
    assert selected
    denominator = len(selected)
    counts = Counter()
    for g in selected:
        counts.update(
            {
                k: g[k]
                for k in (
                    "right",
                    "wrong",
                    "unread",
                    "weak_false_awards",
                    "known_wrong_withdrawn",
                    "valid_tags",
                )
            }
        )
        counts["all_right"] += g["right"] == 4
        counts["all_wrong"] += g["wrong"] == 4
        counts["mixed_known"] += g["right"] > 0 and g["wrong"] > 0
        counts["with_undetermined"] += g["unread"] > 0
    by_c = {}
    for n in range(5):
        block = [g for g in selected if g["unread"] == 0 and g["right"] == n]
        by_c[n] = dict(
            groups=len(block),
            weak_false_awards=sum(g["weak_false_awards"] for g in block),
            tag_minus_weak_pp=pct(average([g["contrasts"]["tag_minus_weak"] for g in block]))
            if block
            else None,
        )
    clean = [g for g in selected if g["ideal_binary_subgroup"]]
    return dict(
        groups=denominator,
        counts=dict(counts),
        complete_by_correct_count=by_c,
        weak_wrong_rate_given_determined_wrong=counts["weak_false_awards"] / counts["wrong"]
        if counts["wrong"]
        else None,
        eligible_for_closed_form=len(clean),
        closed_form_contribution_pp=100 * sum(g["predicted_gain"] for g in clean) / denominator,
        rates_pp={k: pct(average([g["rates"][k] for g in selected])) for k in RULES},
        difference_pp={
            b + "_minus_" + a: pct(average([g["contrasts"][b + "_minus_" + a] for g in selected]))
            for b, a in CONTRASTS
        },
    )


def main():
    data = list(records(OUT / "paired-risk-scored-preaudit.jsonl"))
    declarations = {
        r["i"]: r["declared_value"] for r in records(OUT / "paired-risk-answer-adjudicated.jsonl")
    }
    ids = {r["review_id"] for r in data if r["review_id"] is not None}
    assert set(declarations) == ids
    groups = defaultdict(list)
    for r in data:
        if r["review_id"] is None:
            assert (
                r["mv_supports_explicit_value"]
                and not r["truncated"]
                and r["explicit_correct"] is not None
            )
            r["truth"] = r["explicit_correct"]
            assert len(set(r["pick_units"].values())) == 1
        else:
            val = declarations[r["review_id"]]
            r["truth"] = None if val is None else Fraction(val) == Fraction(r["gold"])
        groups[r["q"]].append(r)
    allq = {r["q"]: r for r in records(OUT / "paired-risk-key.jsonl")}
    keep = set(json.loads((OUT / "paired-risk-screen.json").read_text())["kept_pair_ids"])
    summaries = [group(x, allq[q]) for q, x in groups.items()]
    pairs = defaultdict(dict)
    for g in summaries:
        role = "control" if g["feature"] == "neither" else "flag"
        assert role not in pairs[g["pair"]]
        pairs[g["pair"]][role] = g
    assert set(pairs) == keep
    ds = []
    tag_balanced = []
    random_balanced = []
    disagree_balanced = []
    offer_minus_control = []
    for i, pair in sorted(pairs.items()):
        a, b = pair["flag"], pair["control"]
        assert a["gold"] == b["gold"] and a["ops"] == b["ops"]
        va = a["contrasts"]["tag_minus_weak"]
        vb = b["contrasts"]["tag_minus_weak"]
        diff = minus(va, vb)
        ds.append(dict(pair=i, gold=a["gold"], difference=diff))
        da = a["discordant_tag_pairs"]
        db = b["discordant_tag_pairs"]
        z = 1 if da > db else 0 if da < db else 0.5
        # At budget 1 of 2 groups, gains are expressed across BOTH offered questions.
        tag_balanced.append(times(va, 0.5))
        random_balanced.append(times(plus(va, vb), 0.25))
        disagree_balanced.append(times(plus(times(va, z), times(vb, 1 - z)), 0.5))
        offer_minus_control.append(times(diff, (1 - z) / 2))
    main_diff = average([r["difference"] for r in ds])
    rng = random.Random(2026112701)
    bs = [average([r["difference"] for r in rng.choices(ds, k=len(ds))]) for _ in range(10000)]
    boot = [100 * qtile([r[0] for r in bs], 0.025), 100 * qtile([r[1] for r in bs], 0.975)]
    by_gold = {}
    for gold in sorted({r["gold"] for r in ds}):
        retained = [r["difference"] for r in ds if r["gold"] != gold]
        if retained:
            by_gold[gold] = pct(average(retained))
    both = describe(summaries)
    flagged = describe([p["flag"] for p in pairs.values()])
    control = describe([p["control"] for p in pairs.values()])
    main = dict(
        matched_pairs=len(ds),
        one_group_per_question=True,
        flagged=flagged,
        control=control,
        both=both,
        paired_flag_minus_control_gain_pp=pct(main_diff),
        paired_bootstrap95_pp=boot,
        leave_one_exact_gold_out_pp_extent=[
            min(r[0] for r in by_gold.values()),
            max(r[1] for r in by_gold.values()),
        ]
        if by_gold
        else None,
        pair_opposite_by_known_sign=dict(
            positive=sum(d["difference"][0] > 0 for d in ds),
            negative=sum(d["difference"][1] < 0 for d in ds),
            guaranteed_zero=sum(d["difference"] == [0, 0] for d in ds),
        ),
        one_audited_per_pair_over_all_questions_pp=dict(
            always_flag=pct(average(tag_balanced)),
            random=pct(average(random_balanced)),
            after_generation_tag_disagreement=pct(average(disagree_balanced)),
            flag_minus_disagreement=pct(average(offer_minus_control)),
            flag_minus_random=pct(times(main_diff, 0.25)),
        ),
        assumption="The full-text weak check only sees completion text. Closed form applies only where the numeric truth is known, all format bonuses agree, tag priority reproduces it and weak rewards every correct answer. Matched-pair ranges bound unresolvable final values. The 95% bootstrap across matched pairs is separate and does not estimate model/seed/general benchmark heterogeneity. Audits at 50% frequency refer to this intentionally balanced matched panel.",
    )
    write_rows(OUT / "paired-risk-by-group.jsonl", summaries)
    write_json(OUT / "paired-risk-results.json", main)
    print(
        json.dumps(
            {k: v for k, v in main.items() if k not in ("assumption", "flagged", "control", "both")}
        )
    )


if __name__ == "__main__":
    main()
