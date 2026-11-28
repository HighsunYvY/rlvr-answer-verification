"""Frozen 1.5B reader on native and crossed conclusions; the generator only opens reference-blind inputs."""

from collections import defaultdict
import json
import time
from number_controls import OUT, records
from study_paths import MODEL as MODEL_PATH

MODEL = str(MODEL_PATH)
RULE = (
    "Read the student's submitted solution. Report the numerical answer the student explicitly gives to the question, even when the solution is wrong. "
    "Do not solve or correct the problem. Output only a number (integer, decimal or fraction), or UNKNOWN if the student gives no explicit numerical answer."
)


def main():
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

    panel = list(records(OUT / "terminal-cross-reader-inputs.jsonl"))
    assert panel and len(panel) % 4 == 0
    assert all(set(r) == {"item", "question", "full", "clause"} for r in panel)
    tok = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, padding_side="left", trust_remote_code=False
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    start = time.monotonic()
    model = (
        AutoModelForCausalLM.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .to("cuda")
        .eval()
    )
    cfg = GenerationConfig(
        do_sample=False,
        num_beams=1,
        use_cache=True,
        max_new_tokens=20,
        pad_token_id=tok.pad_token_id,
        eos_token_id=model.generation_config.eos_token_id,
    )
    seen = defaultdict(list)
    for r in panel:
        for view in ("full", "clause"):
            chat = [
                dict(role="system", content=RULE),
                dict(
                    role="user",
                    content="Question:\n"
                    + r["question"]
                    + "\n\nStudent's submitted text:\n"
                    + r[view],
                ),
            ]
            seen[tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)].append(
                (r["item"], view)
            )
    prompts = sorted(seen, key=len)
    largest = 0
    outputs = []
    with torch.inference_mode(), (OUT / "terminal-cross-predicted.jsonl").open("x") as f:
        for i in range(0, len(prompts), 8):
            batch = prompts[i : i + 8]
            x = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            width = x["input_ids"].shape[1]
            largest = max(largest, width)
            assert width + cfg.max_new_tokens <= model.config.max_position_embeddings
            sequences = model.generate(**x, generation_config=cfg)
            assert torch.equal(sequences[:, :width], x["input_ids"])
            text = tok.batch_decode(sequences[:, width:], skip_special_tokens=True)
            for p, v in zip(batch, text, strict=True):
                for item, view in seen[p]:
                    outputs.append((item, view))
                    f.write(json.dumps(dict(item=item, view=view, raw=v)) + "\n")
            f.flush()
    assert len(outputs) == len(set(outputs)) == len(panel) * 2
    info = dict(
        rule=RULE,
        model=MODEL,
        greedy=True,
        max_new_tokens=cfg.max_new_tokens,
        max_input_tokens=largest,
        duplicates_reused=True,
        calls=len(prompts),
        cases=len(panel),
        views=len(outputs),
        seconds=time.monotonic() - start,
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
    )
    with (OUT / "terminal-cross-run.json").open("x") as f:
        json.dump(info, f, indent=2)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
