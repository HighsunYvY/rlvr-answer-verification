"""Re-evaluate numeric and quantity-aware outcomes on the two source-screened populations."""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json

import numpy as np

from verifierlab.inputs.archive_paths import NATURAL_WORK as BASE, records
from verifierlab.selection.artifacts import write_json, write_rows
from verifierlab.selection.replay import keyed_rows
from .bank import panel_directory, protocol_seeds
from .metrics import analyze, group_outcomes, inclusion_weights, weighted_bounds


def summarize_quantities():
    dest = BASE / "quantity-review"
    ds = BASE / "archive"
    raters = [json.loads((dest / f"reader-{code}.json").read_text()) for code in ("a", "b")]
    final = {r["i"]: r["status"] for r in records(dest / "labels.jsonl")}
    public_ids = {r["i"] for r in records(dest / "review.jsonl")}
    assert set(final) == public_ids and set(final.values()) <= {"C", "D", "U"}
    key = list(records(dest / "key.jsonl"))
    meta = {r["q"]: r for r in records(ds / "questions.jsonl")}
    numeric = {r["i"]: r["declared"] for r in records(ds / "adjudicated.jsonl")}
    all_scores = list(records(ds / "scores.jsonl"))
    group = defaultdict(list)
    by_member = {(r["q"], j): (r["i"], final[r["i"]]) for r in key for j in r["members"]}
    discovered = {r["q"] for r in all_scores if r["read_id"] in (61, 83)}
    new_confirmed = []
    uncertain = []
    for r in all_scores:
        v = numeric[r["read_id"]] if r["read_id"] else r["literal"]
        assert v != "?"
        r["numeric_right"] = v != "NA" and Fraction(v) == Fraction(meta[r["q"]]["gold"])
        r["invalid"] = v == "NA"
        item = by_member.get((r["q"], r["j"]))
        assert not r["numeric_right"] or item is not None
        r["sid"], r["target"] = item or (None, "C")
        group[r["q"]].append(r)
        if r["numeric_right"] and r["target"] in ("D", "U"):
            rec = dict(
                q=r["q"],
                j=r["j"],
                i=r["sid"],
                source_discovery=r["q"] in discovered,
                feature=meta[r["q"]]["feature"],
                mv_accepted=bool(r["rewards"]["mathverify"]),
            )
            (new_confirmed if r["target"] == "D" else uncertain).append(rec)
    counts = Counter()
    panel = []
    for q, grp in group.items():
        flag = meta[q]["feature"] in ("prompt", "earlier_rhs")
        counts[flag] += sum(r["numeric_right"] and r["target"] == "D" for r in grp)
        u = sorted({r["sid"] for r in grp if r["numeric_right"] and r["target"] == "U"})
        out = {}
        for rule in ("mathverify", "tag", "last_line", "weak"):
            draws = []
            for take in product((True, False), repeat=len(u)):
                look = dict(zip(u, take))
                y = [
                    r["numeric_right"]
                    and (r["target"] == "C" or r["target"] == "U" and look[r["sid"]])
                    for r in grp
                ]
                draws.append(group_outcomes(grp, rule, y, [r["invalid"] for r in grp]))
            out[rule] = {
                metric: [min(k[metric] for k in draws), max(k[metric] for k in draws)]
                for metric in draws[0]
            }
            out[rule]["confirmed_only"] = {k: draws[0][k] for k in draws[0]}
        panel.append(dict(q=q, flag=int(flag), disagree=sum(r["disagree"] for r in grp), rules=out))

    def totals(selected):
        n = len(selected)
        budget = max(1, (n + 5) // 10)
        rank = {
            "flag": np.array([z["flag"] for z in selected]),
            "random": np.zeros(n, dtype=int),
            "disagreement": np.array([z["disagree"] for z in selected]),
        }
        w = {p: inclusion_weights(r[None, :], budget) for p, r in rank.items()}
        allrules = {}
        for rule in ("mathverify", "tag", "last_line", "weak"):
            out = {}
            for metric in ("right", "pre", "oracle", "gain", "fp", "fn", "fp_only_gain"):
                lo, hi = np.array([z["rules"][rule][metric] for z in selected]).T
                cp = np.array([z["rules"][rule]["confirmed_only"][metric] for z in selected])
                scale = 100 / n if metric in ("pre", "oracle", "gain", "fp_only_gain") else 1
                out[metric] = dict(
                    confirmed_only=float(cp.sum() * scale),
                    interval=[float(lo.sum() * scale), float(hi.sum() * scale)],
                )
                if metric in ("gain", "fp", "fn"):
                    sc = 100 / n if metric == "gain" else 100 / budget

                    def contrast(coeff):
                        lower, upper = weighted_bounds(coeff, lo, hi)
                        return dict(
                            confirmed_only=float((coeff * cp).sum() * sc),
                            interval=[float(lower[0] * sc), float(upper[0] * sc)],
                        )

                    out[metric]["policies"] = {p: contrast(coeff) for p, coeff in w.items()}
                    out[metric]["flag_minus"] = {
                        p: contrast(w["flag"] - w[p]) for p in ("random", "disagreement")
                    }
            allrules[rule] = out
        return dict(n=n, budget=budget, rules=allrules)

    results = dict(
        numeric_success_total=sum(r["numeric_right"] for r in all_scores),
        census_unique_numeric_success=sum(r["right"] for r in key),
        decoys=sum(not r["right"] for r in key),
        independent_sparse_reports=[len(d["cases"]) for d in raters],
        explicit_target_error_numeric_success_occurrences=len(new_confirmed),
        uncertain_numeric_success_occurrences=len(uncertain),
        explicit_target_errors_by_flag={str(k): v for k, v in counts.items()},
        confirmed_details=new_confirmed,
        uncertain_details=uncertain,
        discovery_questions=sorted(discovered),
        all=totals(panel),
        without_two_trigger_questions=totals([z for z in panel if z["q"] not in discovered]),
        note="Sensitivity conditional on previously correct declared numbers. Confidence in reasoning was not judged. Confirmed-only accepts genuinely ambiguous target bindings; interval enumerates their possible validity with duplicate texts tied within a question. Per-question rankings use the same four answers and tie rule; full correction may lower the oracle if every numeric success was a wrong target.",
    )
    write_json(dest / "results.json", results)
    write_rows(dest / "by-question.jsonl", panel)
    x = results["all"]["rules"]["mathverify"]
    print(
        json.dumps(
            dict(
                confirmed=len(new_confirmed),
                uncertain=len(uncertain),
                flags=results["explicit_target_errors_by_flag"],
                main={k: x[k] for k in ("pre", "oracle", "gain", "fp", "fn")},
                excluding_discovery_gain=results["without_two_trigger_questions"]["rules"][
                    "mathverify"
                ]["gain"],
            )
        )
    )


def compare(name):
    ds = BASE / "archive"
    ref = BASE / "reference-review"
    qr = BASE / "quantity-review"
    if name not in ("screened", "precautionary"):
        raise ValueError(f"Unknown source-screened population: {name!r}")
    dest = panel_directory(name)
    source_keys = {r["i"]: r["q"] for r in records(ref / "key.jsonl")}
    decision_file = "decisions.json" if name == "screened" else "precautionary.json"
    protocol = json.loads((ref / "protocol.json").read_text())
    decisions = json.loads((ref / decision_file).read_text())
    excluded = {q: [reason] for q, reason in protocol["trigger_exclusions"].items()}
    for k, reason in decisions["exclude"].items():
        excluded.setdefault(source_keys[int(k)], []).append(reason)
    questions = keyed_rows(ds / "questions.jsonl", "q")
    numeric = keyed_rows(ds / "group-results.jsonl", "q")
    semantic = keyed_rows(qr / "by-question.jsonl", "q")
    if questions.keys() != numeric.keys() or questions.keys() != semantic.keys():
        raise ValueError("Numeric and semantic group records must each cover the original panel exactly once")
    if not excluded.keys() <= questions.keys():
        raise ValueError("Question exclusions must belong to the original panel")
    keep = questions.keys() - excluded.keys()
    group = [row for q, row in semantic.items() if q in keep]
    for row in group:
        q = row["q"]
        flag = questions[q]["feature"] in ("prompt", "earlier_rhs")
        if row["flag"] != flag or row["disagree"] != numeric[q]["disagreements"]:
            raise ValueError(f"Semantic and numeric review priorities differ for {q}")
    dest.mkdir(parents=True, exist_ok=True)
    score = [r for r in records(ds / "scores.jsonl") if r["q"] in keep]
    ids = {r["read_id"] for r in score if r["read_id"] is not None}
    write_json(dest / "excluded.json", excluded)
    write_rows(dest / "questions.jsonl", [r for q, r in questions.items() if q in keep])
    write_rows(dest / "scores.jsonl", score)
    write_rows(dest / "answers.jsonl", [r for r in records(ds / "answers.jsonl") if r["q"] in keep])
    write_rows(
        dest / "adjudicated.jsonl", [r for r in records(ds / "adjudicated.jsonl") if r["i"] in ids]
    )
    analyze(name)
    mainres = json.loads((dest / "results.json").read_text())
    if mainres["n"] != len(keep):
        raise ValueError("Filtered numeric and semantic panels have different question counts")
    assert all(
        z["rules"]["mathverify"]["gain"][0] == z["rules"]["mathverify"]["gain"][1] for z in group
    )
    n = len(keep)
    b = mainres["budget"]
    f = np.array([z["flag"] for z in group])
    d = np.array([z["disagree"] for z in group])
    idx = np.arange(n)[None, :]
    wg = np.array([numeric[t["q"]]["stats"]["weak"]["gain"][0] for t in group])
    mg = np.array([z["rules"]["mathverify"]["gain"][0] for z in group])
    checks = {}

    def delta(ix, a, other):
        left = inclusion_weights(f[ix], b)
        right = inclusion_weights(d[ix], b) if other == "disagreement" else b / n
        return ((left - right) * a[ix]).sum(axis=1) * 100 / n

    for label, a, other in (
        ("numeric_weak_flag_vs_random", wg, "random"),
        ("semantic_mv_flag_vs_random", mg, "random"),
        ("semantic_mv_flag_vs_disagreement", mg, "disagreement"),
    ):
        bs = []
        rng = np.random.default_rng(protocol_seeds()["bootstrap"])
        for _ in range(50):
            ix = rng.integers(n, size=(100, n))
            bs.extend(delta(ix, a, other))
        checks[label] = dict(
            delta_pp=float(delta(idx, a, other)[0]),
            question_bootstrap95_pp=np.quantile(bs, [0.025, 0.975]).tolist(),
        )
    w = {
        "flag": inclusion_weights(f[idx], b)[0],
        "disagreement": inclusion_weights(d[idx], b)[0],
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
