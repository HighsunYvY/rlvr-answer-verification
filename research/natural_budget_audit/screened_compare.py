"""Recompute all main decisions on exactly the same screened questions, with zero substitutions."""

import json
import sys
import numpy as np
from audit_results import analyze, weights
from natural_bank import BASE, write_json, write_rows
from number_controls import records


def main():
    ds = BASE / "archive"
    ref = BASE / "reference-review"
    qr = BASE / "quantity-review"
    name = sys.argv[1] if len(sys.argv) > 1 else "screened"
    assert name in ("screened", "precautionary")
    dest = BASE / name
    dest.mkdir()
    source_keys = {r["i"]: r["q"] for r in records(ref / "key.jsonl")}
    decision_file = "decisions.json" if name == "screened" else "precautionary.json"
    protocol = json.loads((ref / "protocol.json").read_text())
    decisions = json.loads((ref / decision_file).read_text())
    excluded = {q: [reason] for q, reason in protocol["trigger_exclusions"].items()}
    for k, reason in decisions["exclude"].items():
        excluded.setdefault(source_keys[int(k)], []).append(reason)
    qs = list(records(ds / "questions.jsonl"))
    keep = {q["q"] for q in qs if q["q"] not in excluded}
    assert len(keep) + len(excluded) == len(qs)
    score = [r for r in records(ds / "scores.jsonl") if r["q"] in keep]
    ids = {r["read_id"] for r in score if r["read_id"] is not None}
    write_json(dest / "excluded.json", excluded)
    write_rows(dest / "questions.jsonl", [r for r in qs if r["q"] in keep])
    write_rows(dest / "scores.jsonl", score)
    write_rows(dest / "answers.jsonl", [r for r in records(ds / "answers.jsonl") if r["q"] in keep])
    write_rows(
        dest / "adjudicated.jsonl", [r for r in records(ds / "adjudicated.jsonl") if r["i"] in ids]
    )
    analyze(name)
    mainres = json.loads((dest / "results.json").read_text())
    group = [z for z in records(qr / "by-question.jsonl") if z["q"] in keep]
    assert all(
        z["rules"]["mathverify"]["gain"][0] == z["rules"]["mathverify"]["gain"][1] for z in group
    )
    n = len(group)
    b = mainres["budget"]
    f = np.array([z["flag"] for z in group])
    d = np.array([z["disagree"] for z in group])
    rng = np.random.default_rng(2026112817)
    idx = np.arange(n)[None, :]
    original = {z["q"]: z for z in records(ds / "group-results.jsonl")}
    wg = np.array([original[t["q"]]["stats"]["weak"]["gain"][0] for t in group])
    mg = np.array([z["rules"]["mathverify"]["gain"][0] for z in group])
    checks = {}

    def delta(ix, a, other):
        left = weights(f[ix], b)
        right = weights(d[ix], b) if other == "disagreement" else b / n
        return ((left - right) * a[ix]).sum(axis=1) * 100 / n

    for label, a, other in (
        ("numeric_weak_flag_vs_random", wg, "random"),
        ("semantic_mv_flag_vs_random", mg, "random"),
        ("semantic_mv_flag_vs_disagreement", mg, "disagreement"),
    ):
        bs = []
        rng = np.random.default_rng(2026112817)
        for _ in range(50):
            ix = rng.integers(n, size=(100, n))
            bs.extend(delta(ix, a, other))
        checks[label] = dict(
            delta_pp=float(delta(idx, a, other)[0]),
            question_bootstrap95_pp=np.quantile(bs, [0.025, 0.975]).tolist(),
        )
    w = {
        "flag": weights(f[idx], b)[0],
        "disagreement": weights(d[idx], b)[0],
        "random": np.full(n, b / n),
    }
    sem = {}
    for rule in ("mathverify", "last_line", "tag", "weak"):
        met = {}
        for k in ("right", "fp", "fn", "pre", "oracle", "gain", "fp_only_gain"):
            lo, hi = np.array([t["rules"][rule][k] for t in group]).T
            unit = 100 / n if k in ("pre", "oracle", "gain", "fp_only_gain") else 1
            met[k] = dict(overall=[float(lo.sum() * unit), float(hi.sum() * unit)])
            if k in ("gain", "fp", "fn"):
                scale = 100 / n if k == "gain" else 1
                met[k]["per_budget"] = {
                    p: [float((lo * wi).sum() * scale), float((hi * wi).sum() * scale)]
                    for p, wi in w.items()
                }
        sem[rule] = met
    inc = json.loads((qr / "results.json").read_text())
    confirmed = [r for r in inc["confirmed_details"] if r["q"] in keep]
    uncertain = [r for r in inc["uncertain_details"] if r["q"] in keep]
    out = dict(
        n=n,
        answered=4 * n,
        budget=b,
        excluded=excluded,
        primary_flagged=mainres["flagged_questions"],
        sensitivity_semantic=sem,
        confirmed_semantic_occurrences=confirmed,
        uncertain_semantic_occurrences=uncertain,
        semantic_questions_with_recoverable_default_choices=[
            dict(q=t["q"], flag=t["flag"], gain=t["rules"]["mathverify"]["gain"])
            for t in group
            if t["rules"]["mathverify"]["gain"][1] > 0
        ],
        paired_checks=checks,
        units="Numerical results use the scored literal final; sensitivity additionally invalidates an explicitly incompatible final target among numeric successes. Sensitivity fields pre/oracle/gain/fp_only_gain are percentages or percentage points; fp/fn/right are counts; their per_budget are the expected error counts found across the entire audit budget.",
    )
    write_json(dest / "comparison.json", out)
    print(
        json.dumps(
            dict(
                n=n,
                budget=b,
                flag=out["primary_flagged"],
                excluded=sorted(excluded),
                sem=sem["mathverify"],
                confirmed=[r["q"] for r in confirmed],
                checks=checks,
            )
        )
    )


if __name__ == "__main__":
    main()
