"""Greedy, reference-blind extraction with one unmodified 1.5B model. No optimization."""

from collections import defaultdict
import json
import random
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from reader_panel import OUT, messages

from study_paths import MODEL as MODEL_PATH

MODEL = str(MODEL_PATH)


def numeric_or_special(text):
    answer = text.strip()
    if answer.upper() == "UNKNOWN":
        return "UNKNOWN"
    if re.fullmatch(r"[0-9]+", answer):
        return str(int(answer))
    return "UNPARSEABLE"


def main():
    if (OUT / "reader-raw.jsonl").exists():
        raise RuntimeError("run already complete")
    source = [json.loads(line) for line in (OUT / "reader-panel.jsonl").read_text().splitlines()]
    evaluation = []
    for row in source:
        for view in ("full", "target", "hidden"):
            m = messages(row, view)
            evaluation.append((row["item"], view, m))
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    cases = defaultdict(list)
    for item, view, m in evaluation:
        txt = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
        cases[txt].append((item, view))
    ordered = sorted(cases)
    random.Random(71605).shuffle(ordered)
    lengths = [len(x.split()) for x in ordered]
    assert max(lengths) < 200 and len(evaluation) == 1296
    free, total = torch.cuda.mem_get_info()
    if free < 9 * 1024**3:
        raise RuntimeError("GPU has insufficient spare memory for the isolated run")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to("cuda")
    model.eval()
    torch.manual_seed(42)
    started = time.time()
    output = {}
    with torch.inference_mode():
        for pos in range(0, len(ordered), 24):
            batch = ordered[pos : pos + 24]
            tokenized = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(
                "cuda"
            )
            generated = model.generate(
                **tokenized,
                do_sample=False,
                max_new_tokens=10,
                pad_token_id=tok.pad_token_id,
                use_cache=True,
            )
            responses = tok.batch_decode(
                generated[:, tokenized["input_ids"].shape[1] :], skip_special_tokens=True
            )
            for prompt, resp in zip(batch, responses, strict=True):
                for item, view in cases[prompt]:
                    assert (item, view) not in output
                    output[item, view] = {
                        "item": item,
                        "view": view,
                        "output": resp,
                        "label": numeric_or_special(resp),
                    }
    assert len(output) == len(evaluation)
    temp = OUT / "reader-raw.partial"
    with temp.open("x") as f:
        for key in sorted(output):
            f.write(json.dumps(output[key]) + "\n")
    temp.rename(OUT / "reader-raw.jsonl")
    params = dict(
        model=MODEL,
        method="greedy",
        new_token_limit=10,
        batch=24,
        unique_prompts=len(ordered),
        scored_views=len(output),
        elapsed_seconds=time.time() - started,
        peak_allocated_mib=torch.cuda.max_memory_allocated() / 1048576,
        peak_reserved_mib=torch.cuda.max_memory_reserved() / 1048576,
    )
    with (OUT / "reader-run.json").open("x") as f:
        json.dump(params, f, indent=2)
    print(json.dumps(params), flush=True)


if __name__ == "__main__":
    main()
