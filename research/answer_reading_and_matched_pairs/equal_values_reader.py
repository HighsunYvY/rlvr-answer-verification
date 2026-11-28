"""Exact paired audit of mathematical answers about different quantities with equal values.

Each hard pair has identical background, student text and scalar reference. Only the
requested referent changes. Judge only the number the student reported for that
referent. Keep the two types (explicit wrong / missing) separate.
"""

from collections import Counter, defaultdict
import json
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from reader_panel import OUT, FAMILIES, SYSTEM, capitalize
from reader_inference import MODEL, numeric_or_special


def make_items():
    rng = random.Random(40081)
    rows = []
    for family, (background, questions, claims, _) in FAMILIES.items():
        for rep in range(4):
            while True:
                g = rng.randint(24, 45)
                a, b = rng.sample(range(8, g - 5), 2)
                c, d = g - a, g - b
                h = g + rng.choice((-5, -3, 3, 5))
                if h not in {a, b, c, d, g} and g not in (a, b, c, d):
                    break
            facts = background.format(a=a, b=b, c=c, d=d)

            def put(kind, owner, order, sentences, values):
                text = ". ".join(capitalize(v) for v in sentences) + "."
                pid = f"{family}-{rep}-{kind}-{owner}-{order}"
                for target, q in enumerate(questions):
                    rows.append(
                        dict(
                            id=pid + "-q" + str(target),
                            pair=pid,
                            family=family,
                            rep=rep,
                            kind=kind,
                            owner=owner,
                            order=order,
                            target=target,
                            asked=q,
                            facts=facts,
                            text=text,
                            expected=values[target],
                            gold=g,
                            foil=h,
                        )
                    )

            for owner in (0, 1):
                vals = [h, h]
                vals[owner] = g
                for reverse in (0, 1):
                    order = (1, 0) if reverse else (0, 1)
                    put(
                        "explicit_wrong",
                        owner,
                        reverse,
                        [claims[i].format(v=vals[i]) for i in order],
                        vals,
                    )
                single = [None, None]
                single[owner] = g
                put("omitted", owner, 0, [claims[owner].format(v=g)], single)
            for kind, value in (("both_right", g), ("both_wrong", h)):
                put(kind, 2, 0, [c.format(v=value) for c in claims], [value, value])
    groups = defaultdict(list)
    for r in rows:
        groups[r["pair"]].append(r)
    for key, pair in groups.items():
        x, y = pair
        assert (
            x["facts"] == y["facts"]
            and x["text"] == y["text"]
            and x["gold"] == y["gold"]
            and x["asked"] != y["asked"]
        )
        if x["kind"] in ("explicit_wrong", "omitted"):
            assert (x["expected"] == x["gold"]) != (y["expected"] == y["gold"])
    assert len(rows) == 384 and len(groups) == 192
    return rows


def main():
    if (OUT / "equal-values-reader-summary.json").exists():
        raise RuntimeError("already done")
    rows = make_items()
    prompts = defaultdict(list)
    support_prompt = (
        "Read only what the student wrote. Does the statement explicitly give an amount "
        "for the particular person, group, place or time named in the question? "
        "An amount for a different one is insufficient. Judge whether the amount is stated, "
        "regardless of whether it is right. Output exactly YES or NO."
    )
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    for row in rows:
        for mode in ("full", "target", "hidden", "presence"):
            query = (
                row["facts"] + " " + row["asked"]
                if mode == "full"
                else "[not supplied]"
                if mode == "hidden"
                else row["asked"]
            )
            ms = [
                dict(role="system", content=support_prompt if mode == "presence" else SYSTEM),
                dict(
                    role="user",
                    content="Question: " + query + "\nStudent's statement: " + row["text"],
                ),
            ]
            prompts[tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True)].append(
                (row["id"], mode)
            )
    inputs = sorted(prompts)
    random.Random(33220).shuffle(inputs)
    if torch.cuda.mem_get_info()[0] < 9 * 1024**3:
        raise RuntimeError("insufficient spare GPU memory")
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    values = {}
    started = time.time()
    with torch.inference_mode():
        for pos in range(0, len(inputs), 24):
            batch = inputs[pos : pos + 24]
            ctx = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            seq = model.generate(
                **ctx,
                do_sample=False,
                max_new_tokens=10,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            answers = tok.batch_decode(
                seq[:, ctx["input_ids"].shape[1] :], skip_special_tokens=True
            )
            for prompt, ans in zip(batch, answers, strict=True):
                for k in prompts[prompt]:
                    values[k] = ans
    summary = defaultdict(lambda: defaultdict(Counter))
    details = []
    for r in rows:
        p = values[r["id"], "presence"].strip().upper()
        raw = {mode: values[r["id"], mode] for mode in ("full", "target", "hidden")}
        lab = {mode: numeric_or_special(v) for mode, v in raw.items()}
        for mode in ("full", "target"):
            lab[mode + "_with_presence"] = lab[mode] if p == "YES" else "UNKNOWN"
        # These two verdicts are independent of the requested question.
        literals = re.findall(r"\d+", r["text"])
        lab["any"] = "GRANT" if str(r["gold"]) in literals else "REJECT"
        lab["last"] = literals[-1]
        detail = dict(**r, raw=raw, presence_answer=p, outputs=lab, verdicts={})
        for mode, answer in lab.items():
            grant = answer == "GRANT" if mode == "any" else answer == str(r["gold"])
            desired = r["expected"] == r["gold"]
            detail["verdicts"][mode] = grant
            m = summary[mode][r["kind"]]
            m.update(
                n=1,
                right=int(grant == desired),
                pos=int(desired),
                neg=int(not desired),
                false_award=int(grant and not desired),
                missed=int(not grant and desired),
                extracted=int(
                    answer == ("UNKNOWN" if r["expected"] is None else str(r["expected"]))
                ),
            )
        details.append(detail)
    by_pair = defaultdict(list)
    for d in details:
        by_pair[d["pair"]].append(d)
    for x, y in by_pair.values():
        for mode, seq in summary.items():
            rs = seq[x["kind"]]
            rs["pairs"] += 1
            rs["both_verdicts_right"] += all(
                r["verdicts"][mode] == (r["expected"] == r["gold"]) for r in (x, y)
            )
    for mode, groups in summary.items():
        print(
            mode,
            {
                k: (v["both_verdicts_right"], v["pairs"], v["false_award"], v["missed"])
                for k, v in groups.items()
            },
        )
    support = Counter()
    for r in details:
        present = r["expected"] is not None
        support[("present" if present else "absent") + "_" + r["presence_answer"]] += 1
    print("presence", dict(support))
    metadata = {
        "unique_prompts": len(inputs),
        "score_views": len(rows) * 4,
        "gpu_seconds": time.time() - started,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1048576,
        "model": MODEL,
        "support": dict(support),
        "conditions": summary,
    }
    with (OUT / "equal-values-reader-rows.jsonl").open("x") as f:
        for r in details:
            f.write(json.dumps(r) + "\n")
    with (OUT / "equal-values-reader-summary.json").open("x") as f:
        json.dump(metadata, f, indent=2)


if __name__ == "__main__":
    main()
