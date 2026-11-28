"""Estimate equal-cost auditing policies on exactly the same four candidates per question."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
import sys
import numpy as np
from natural_bank import BASE, write_json, write_rows
from number_controls import records

RULES = ("mathverify", "last_line", "tag", "weak")
FIELDS = ("pre", "oracle", "gain", "fp", "fn", "fp_only_gain", "invalid_positive", "right", "wrong")
POLICIES = ("random", "flag", "disagreement")


def picks(rewards, formats):
    scores = [5 * r + f for r, f in zip(rewards, formats, strict=True)]
    m = max(scores)
    n = scores.count(m)
    return [int(s == m) / n for s in scores]


def middle(group, rule, truth, absent):
    lab = list(truth)
    rw = [r["rewards"][rule] for r in group]
    fmt = [r["format"] for r in group]

    def pick(scores):
        return sum(v * p for v, p in zip(lab, picks(scores, fmt), strict=True))

    base = pick(rw)
    top = int(any(lab))
    return dict(
        pre=base,
        oracle=top,
        gain=top - base,
        fp=sum(r and not y for r, y in zip(rw, lab)),
        fn=sum(not r and y for r, y in zip(rw, lab)),
        fp_only_gain=pick([r * y for r, y in zip(rw, lab)]) - base,
        invalid_positive=sum(r and a for r, a in zip(rw, absent)),
        right=sum(lab),
        wrong=sum(not y and not a for y, a in zip(lab, absent)),
    )


def weights(rank, budget):
    # Rows are bootstrap resamples; return exact marginal inclusion probabilities for random ties.
    w = np.zeros(rank.shape, dtype=float)
    left = np.full(rank.shape[0], budget, dtype=float)
    for level in range(int(rank.max()), -1, -1):
        mask = rank == level
        n = mask.sum(axis=1)
        amount = np.minimum(n, left)
        w += mask * np.divide(amount, n, out=np.zeros_like(left), where=n != 0)[:, None]
        left -= amount
    assert np.allclose(w.sum(axis=1), budget)
    return w


def weighted_bounds(w, lo, hi):
    pos = np.maximum(w, 0)
    neg = np.minimum(w, 0)
    return (pos * lo + neg * hi).sum(axis=1), (pos * hi + neg * lo).sum(axis=1)


def analyze(name):
    ds = BASE / name
    meta = {r["q"]: r for r in records(ds / "questions.jsonl")}
    reads = {r["i"]: r["declared"] for r in records(ds / "adjudicated.jsonl")}
    scores = list(records(ds / "scores.jsonl"))
    by_q = defaultdict(list)
    assert set(reads) == {r["read_id"] for r in scores if r["read_id"] is not None}
    unavailable = Counter()
    for r in scores:
        raw = r["literal"] if r["read_id"] is None else reads[r["read_id"]]
        assert raw is not None
        if raw in ("?", "NA"):
            unavailable[raw] += 1
        r["declared"] = raw
        by_q[r["q"]].append(r)
    assert set(meta) == set(by_q)
    groups = []
    aggregate = defaultdict(list)
    for q, info in meta.items():
        group = sorted(by_q[q], key=lambda r: r["j"])
        assert [r["j"] for r in group] == [0, 1, 2, 3]
        unknown = sorted({r["read_id"] for r in group if r["declared"] == "?"})
        candidates = []
        for assign in product((False, True), repeat=len(unknown)):
            lut = dict(zip(unknown, assign))
            y = []
            for r in group:
                v = r["declared"]
                y.append(
                    lut[r["read_id"]]
                    if v == "?"
                    else v != "NA" and Fraction(v) == Fraction(info["gold"])
                )
            candidates.append(y)
        draws = {}
        for rule in RULES:
            cases = [
                middle(group, rule, y, [r["declared"] == "NA" for r in group]) for y in candidates
            ]
            draws[rule] = {k: [min(d[k] for d in cases), max(d[k] for d in cases)] for k in FIELDS}
            aggregate[rule].append(draws[rule])
        groups.append(
            dict(
                q=q,
                feature=info["feature"],
                disagreements=sum(r["disagree"] for r in group),
                stats=draws,
            )
        )
    n = len(groups)
    budget = max(1, (n + 5) // 10)
    flag = np.array([g["feature"] in ("prompt", "earlier_rhs") for g in groups], dtype=int)
    dis = np.array([g["disagreements"] for g in groups])
    ranks = dict(random=np.zeros(n, dtype=int), flag=flag, disagreement=dis)
    points = {p: weights(r[None, :], budget) for p, r in ranks.items()}
    res = {}
    for rule, gg in aggregate.items():
        metrics = {k: np.array([g[k] for g in gg], dtype=float).T for k in FIELDS}
        subsets = {
            "all": np.ones(n, dtype=bool),
            "flag": flag.astype(bool),
            "other": ~flag.astype(bool),
        }
        detail = {}
        for label, mask in subsets.items():
            if not mask.any():
                continue
            detail[label] = dict(
                questions=int(mask.sum()),
                sum={k: v[:, mask].sum(axis=1).tolist() for k, v in metrics.items()},
                recoverable_groups=(metrics["gain"][:, mask] > 1e-12).sum(axis=1).tolist(),
                groups_improved_by_removing_false_awards=(metrics["fp_only_gain"][:, mask] > 1e-12)
                .sum(axis=1)
                .tolist(),
            )
        pol = {}
        for p, w in points.items():

            def calc(field, scale):
                a, b = weighted_bounds(w, *metrics[field])
                return [float(a[0] * scale), float(b[0] * scale)]

            pol[p] = dict(
                fp_per100audits=calc("fp", 100 / budget),
                fn_per100audits=calc("fn", 100 / budget),
                selection_gain_pp=calc("gain", 100 / n),
                fp_only_gain_pp=calc("fp_only_gain", 100 / n),
            )
        res[rule] = dict(by_group=detail, policies=pol)
    rng = np.random.default_rng(2026112817)
    primary = aggregate["mathverify"]
    contrasts = {}
    pairs = (("flag", "random"), ("flag", "disagreement"), ("disagreement", "random"))
    for a, b in pairs:
        contrasts[a + "_minus_" + b] = {}
    for field, scale in (("gain", 100 / n), ("fp", 100 / budget)):
        lo, hi = np.array([g[field] for g in primary], dtype=float).T
        boot = {pair: [[], []] for pair in pairs}
        saved_state = rng.bit_generator.state
        for _ in range(50):
            ix = rng.integers(n, size=(100, n))
            w = {p: weights(r[ix], budget) for p, r in ranks.items()}
            for a, b in pairs:
                low, high = weighted_bounds(w[a] - w[b], lo[ix], hi[ix])
                boot[a, b][0].extend(low * scale)
                boot[a, b][1].extend(high * scale)
        rng.bit_generator.state = saved_state
        for a, b in pairs:
            x, y = weighted_bounds(points[a] - points[b], lo, hi)
            lower, upper = boot[a, b]
            contrasts[a + "_minus_" + b][field] = dict(
                estimate=[float(x[0] * scale), float(y[0] * scale)],
                question_bootstrap95=[
                    float(np.quantile(lower, 0.025)),
                    float(np.quantile(upper, 0.975)),
                ],
            )
    main = res["mathverify"]["by_group"]
    gl = main["all"]["sum"]["gain"]
    z = main.get("flag", {}).get("groups_improved_by_removing_false_awards", [0, 0])
    headroom = [float(x * 100 / n) for x in gl]
    flag_n = int(flag.sum())

    def zero_upper(nr):
        return 100 * (1 - 0.05 ** (1 / nr)) if nr else None

    archival_proceed = bool(gl[0] >= 1 - 1e-12 or z[0] > 0)
    gate_uncertain = bool((gl[1] >= 1 - 1e-12 or z[1] > 0) and not archival_proceed)
    prospective_success = contrasts["flag_minus_disagreement"]["gain"]["estimate"][
        0
    ] >= 0.5 and all(
        contrasts["flag_minus_" + p]["gain"]["question_bootstrap95"][0] > 0
        for p in ("random", "disagreement")
    )
    out = dict(
        bank=name,
        n=n,
        responses=4 * n,
        budget=budget,
        reference_no_final_or_ambiguous=dict(unavailable),
        flagged_questions=flag_n,
        disagreement_questions=int(np.sum(dis > 0)),
        feature_counts=dict(Counter(g["feature"] for g in groups)),
        results=res,
        paired_contrasts=contrasts,
        primary_oracle_headroom_pp=headroom,
        gate=dict(
            archive_signal=archival_proceed,
            indeterminate=gate_uncertain,
            prospective_go_second_model=bool(prospective_success),
        ),
        zero_event_one_sided95_incidence_upper_pp_if_observed_zero=dict(
            all=zero_upper(n), flag=zero_upper(flag_n)
        ),
        notes="Four responses per paid question. Gaps are expected correct selections per 100 questions, bootstrap by question. FP includes acceptance without a final declaration; the separate invalid-positive count identifies it. Min/max assign any genuinely ambiguous final readings and do not create new responses. Same-output historical reanalysis and prospective bank are reported separately.",
    )
    write_json(ds / "results.json", out)
    write_rows(ds / "group-results.jsonl", groups)
    print(
        json.dumps(
            dict(
                n=n,
                flag=flag_n,
                mv=main,
                policies=res["mathverify"]["policies"],
                contrasts=contrasts,
                gate=out["gate"],
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    analyze(sys.argv[1])
