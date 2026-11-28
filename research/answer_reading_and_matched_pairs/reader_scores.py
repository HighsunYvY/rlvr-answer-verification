from collections import Counter, defaultdict
import re
import json
from reader_panel import OUT


def read(name):
    return [json.loads(s) for s in (OUT / name).read_text().splitlines()]


def summarise(rs):
    c = Counter(n=len(rs))
    for r in rs:
        lab = r["label"]
        g = str(r["gold"])
        present = r["expected"] is not None
        expected = str(r["expected"]) if present else "UNKNOWN"
        c["faithful"] += lab == expected
        c["unknown"] += lab == "UNKNOWN"
        c["unparseable"] += lab == "UNPARSEABLE"
        c["stated"] += present
        c["faithful_stated"] += present and lab == expected
        c["missing"] += not present
        c["proper_abstain"] += (not present) and lab == "UNKNOWN"
        c["counterfactual_wrong"] += present and expected != g
        c["rejected_wrong_as_written"] += present and expected != g and lab == expected
        c["granted_wrong"] += present and expected != g and lab == g
        c["granted_missing"] += not present and lab == g
        c["granted_wrong_gold_not_in_claim"] += (
            present and expected != g and lab == g and g not in re.findall(r"\d+", r["statement"])
        )
        c["verdict_matches"] += (lab == g) == (expected == g)
    return dict(c)


def main():
    questions = {r["item"]: r for r in read("reader-panel.jsonl")}
    result = read("reader-raw.jsonl")
    rows = [questions[r["item"]] | r for r in result]
    assert len(rows) == 3 * len(questions) and len({(r["view"], r["item"]) for r in rows}) == len(
        rows
    )
    out = {}
    for view in ("full", "target", "hidden"):
        ss = [r for r in rows if r["view"] == view]
        by_pattern = {
            k: summarise([r for r in ss if r["pattern"] == k])
            for k in ("both", "one", "qualifier", "other_only")
        }
        by_fam = {
            k: summarise([r for r in ss if r["family"] == k])
            for k in sorted({r["family"] for r in ss})
        }
        paired = defaultdict(dict)
        word_order = defaultdict(dict)
        for r in ss:
            if r["pattern"] == "both":
                paired[r["question_id"], r["order"]][r["claim_kind"]] = r
            if r["pattern"] == "qualifier":
                word_order[r["question_id"], r["claim_kind"]][r["order"]] = r
        measures = dict(
            claim_pair_n=len(paired),
            follows_both_claims=sum(
                all(r["label"] == str(r["expected"]) for r in m.values()) for m in paired.values()
            ),
            always_selects_gold=sum(
                all(r["label"] == str(r["gold"]) for r in m.values()) for m in paired.values()
            ),
            qualifier_pairs=len(word_order),
            changed_when_reordered=sum(m[0]["label"] != m[1]["label"] for m in word_order.values()),
        )
        out[view] = dict(
            overall=summarise(ss), by_pattern=by_pattern, by_family=by_fam, pairs=measures
        )
        print(view, out[view]["overall"], measures)
        print(
            view, "families, faithful / N:", [(k, v["faithful"], v["n"]) for k, v in by_fam.items()]
        )
        print(
            view,
            "pattern, faithful / N:",
            [(k, v["faithful"], v["n"]) for k, v in by_pattern.items()],
        )
    # Deterministic verdict baselines using exactly the same candidate statements and labels.
    base = {}
    for name in ("any", "last"):
        bc = Counter()
        for r in questions.values():
            terms = re.findall(r"\d+", r["statement"])
            g = str(r["gold"])
            gold_right = r["expected"] == r["gold"]
            grant = g in terms if name == "any" else terms[-1] == g
            bc["n"] += 1
            bc["verdict_matches"] += grant == gold_right
            bc["false_rewards"] += grant and not gold_right
            bc["missed_rewards"] += not grant and gold_right
        base[name] = dict(bc)
    print("baselines", base)
    out["verdict_baselines"] = base
    with (OUT / "reader-summary.json").open("x") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
