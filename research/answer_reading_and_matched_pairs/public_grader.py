"""Run the published Math-Verify 0.9.0 defaults on archived, fixed model outputs."""

from collections import Counter, defaultdict
from importlib import metadata
import inspect
import json
from math_verify import parse, verify
from number_controls import OUT, RUN, records, verifier, diagnose_final_answer
from processbench_occurrence import simple, question_key


def proc_items():
    refs = defaultdict(set)
    for r in records(OUT / "qwen-math-reference.jsonl"):
        refs[question_key(r["problem"])].add(str(r["answer"]).strip())
    for r in json.loads((OUT / "processbench-math.json").read_text()):
        choices = refs[question_key(r["problem"])]
        if len(choices) != 1:
            continue
        g = simple(next(iter(choices)))
        if g is not None:
            yield ("ProcessBench", r["id"], g, "\n\n".join(r["steps"]), r["final_answer_correct"])


def development_items():
    for seed in (42, 43, 44):
        directory = RUN / f"s{seed}-e3-train"
        rows = records(directory / "reward-rollouts.jsonl")
        n = 0
        for batch in records(directory / "reward-inputs.jsonl"):
            for i, (part, q) in enumerate(zip(batch["partition"], batch["sample_id"], strict=True)):
                r = next(rows)
                assert r["source_sample_id"] == q and r["sample_id"] == f"call{batch['call']}:{i}"
                if part != "validation" or batch["optimizer_step"] != 300:
                    continue
                n += 1
                yield (
                    f"E3dev{seed}",
                    f"{q}/{r['sample_id']}",
                    r["ground_truth"],
                    r["completion"],
                    diagnose_final_answer(r)["explicit_final_correct"],
                )
        assert n == 512 and next(rows, None) is None


def main():
    got = defaultdict(Counter)
    discrepancies = []
    ref_cache = {}
    version = metadata.version("math-verify")
    assert version == "0.9.0"
    for values in (proc_items(), development_items()):
        for dataset, k, ref, text, correct in values:
            key = str(verifier.normalize_number(ref))
            if key not in ref_cache:
                gold = parse(r"$\boxed{" + ref + "}$")
                assert gold and verify(gold, gold)
                ref_cache[key] = gold
            predicted = parse(text)
            official = bool(verify(ref_cache[key], predicted)) if predicted else False
            weak = verifier.weak_verifier(text, ref)
            g = got[dataset]
            state = {True: "right", False: "wrong", None: "unknown"}[correct]
            g[state] += 1
            g[state + "_parser_nonempty"] += bool(predicted)
            g[state + "_MV_positive"] += official
            g[state + "_weak_positive"] += weak
            if correct is not None and official != correct:
                discrepancies.append(
                    dict(
                        dataset=dataset,
                        id=k,
                        ref=ref,
                        claimed_correct=correct,
                        verifier_positive=official,
                        parsed=[str(v)[:250] for v in predicted],
                        characters=len(text),
                    )
                )
    conf = {
        "package": version,
        "antlr": metadata.version("antlr4-python3-runtime"),
        "latex2sympy2": metadata.version("latex2sympy2-extended"),
        "parse_signature": str(inspect.signature(parse)),
        "verify_signature": str(inspect.signature(verify)),
        "counts": {k: dict(v) for k, v in got.items()},
    }
    print(json.dumps(conf["counts"], indent=2))
    with (OUT / "math-verify-default-summary.json").open("x") as f:
        json.dump(conf, f, indent=2)
    with (OUT / "math-verify-default-disagreements.jsonl").open("x") as f:
        for r in discrepancies:
            f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
