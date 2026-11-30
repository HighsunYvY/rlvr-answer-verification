"""Finite-population interval for additional correct archived answers; locked selection and readings."""

import json
from collections import Counter, defaultdict
from fractions import Fraction
from math import comb
from verifierlab.scoring import verifier
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, RUN, records
from verifierlab.scoring.evaluate import diagnose_final_answer


def limits(pop, size, successes):
    denom = comb(pop, size)
    compatible = []
    for k in range(pop + 1):
        lo = max(0, size - (pop - k))
        hi = min(size, k)
        mass = {x: comb(k, x) * comb(pop - k, size - x) for x in range(lo, hi + 1)}
        assert sum(mass.values()) == denom
        below = sum(p for x, p in mass.items() if x <= successes)
        above = sum(p for x, p in mass.items() if x >= successes)
        if below * 40 >= denom and above * 40 >= denom:
            compatible.append(k)
    assert compatible
    return min(compatible), max(compatible)


def frac(s):
    return None if s is None else Fraction(str(s).replace(",", "").replace("−", "-"))


def main():
    key = {r["i"]: r for r in records(OUT / "baseline-audit-key.jsonl")}
    lab = {r["i"]: r for r in records(OUT / "baseline-audit-readings-before-key.jsonl")}
    assert set(key) == set(lab) == set(range(1, 81))
    panel = defaultdict(Counter)
    control_values = []
    scores = []
    known = {}
    for arm in ("E0", "E1"):
        for r in records(RUN / (arm.lower() + "-test") / "scored.jsonl"):
            final = diagnose_final_answer(r)
            if final["explicit_final_answer"] is not None:
                known[arm, r["sample_id"]] = final["explicit_final_answer"]
    for i, k in key.items():
        ans = frac(lab[i]["declared"])
        gold = frac(k["gold"])
        status = "unresolved" if ans is None else "right" if ans == gold else "wrong"
        panel[k["arm"], k["stratum"]][status] += 1
        if k["stratum"] != "unknown":
            parsed = known[k["arm"], k["id"]]
            if verifier.normalize_number(parsed) != verifier.normalize_number(lab[i]["declared"]):
                control_values.append(i)
        scores.append(dict(**k, declared=lab[i]["declared"], status=status))
    a = panel["E0", "unknown"]
    b = panel["E1", "unknown"]
    assert sum(a.values()) == 48 and sum(b.values()) == 16
    lo, hi = limits(430, 48, a["right"])
    maxhi = limits(430, 48, a["right"] + a["unresolved"])[1]
    e1 = 403 + b["right"]
    e1hi = e1 + b["unresolved"]
    e0_point = 258 + 430 * a["right"] / 48
    total0_ci = [258 + lo, 258 + hi]
    totaldiff_ci = [(e1 - total0_ci[1]) / 800, (e1 - total0_ci[0]) / 800]
    totaldiff_uncertain = [(e1 - (258 + maxhi)) / 800, (e1hi - (258 + lo)) / 800]
    result = dict(
        population="stored baseline outputs only, 800 each; original known labels retained",
        counts={arm + ":" + k: dict(v) for (arm, k), v in panel.items()},
        unique_questions={
            arm + ":" + s: len({r["q"] for r in scores if r["arm"] == arm and r["stratum"] == s})
            for arm, s in panel
        },
        control_value_disagreement_indices=control_values,
        extra_correct_e0_estimate=430 * a["right"] / 48,
        extra_correct_e0_exact95_total=[lo, hi],
        e0_correct_estimate=e0_point,
        e0_percent_estimate=e0_point / 8,
        e0_correct_total_interval=total0_ci,
        e1_correct_count=e1,
        e1_percent=e1 / 8,
        e0_additional_needed_for_strictly_more_than_e1=e1 - 258 + 1,
        estimate_e1_minus_e0=(e1 - e0_point) / 800,
        finite_population95_e1_minus_e0=totaldiff_ci,
        finite_population95_allowing_unresolved_correct=totaldiff_uncertain,
    )
    with (OUT / "baseline-audit-summary.json").open("x") as f:
        json.dump(result, f, indent=2)
    with (OUT / "baseline-audit-scores.jsonl").open("x") as f:
        for row in scores:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
