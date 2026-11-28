"""Secondary contrast: limit numeric successes to answers that refer to the requested quantity.
Reference readings are locked independently of the question-level risk flags and gold answers.
"""

from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
import json
import numpy as np
from audit_results import middle, weights, weighted_bounds
from natural_bank import BASE, write_json, write_rows
from number_controls import records


def main():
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
                draws.append(middle(grp, rule, y, [r["invalid"] for r in grp]))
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
        w = {p: weights(r[None, :], budget) for p, r in rank.items()}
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


if __name__ == "__main__":
    main()
