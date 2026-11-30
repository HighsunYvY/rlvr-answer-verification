"""Paired greedy natural-output measurement on pre-screened, unused official training questions."""

from contextlib import nullcontext
import json
import random
import time

from verifierlab.inputs.archive_paths import MODEL, NUMBER_WORK as OUT, RUN, records
from verifierlab.inputs.data import INSTRUCTION

EXCLUDE = {
    8: "The inventory held over from yesterday until today's sale is unstated.",
    10: "Three apples for the first six months can denote a period total or a monthly price.",
    17: "Number of weekly doublings between week one and a month later is not fixed.",
    24: "Fifty-percent shrinkage may concern linear dimensions or volume.",
    35: "Three times more versus three times as many is ambiguous; one reading also makes the stated total impossible.",
    38: "Text says last leg is twice the first three combined; the key counts it only once.",
    42: "There are 11 adjacent floor transitions between 12 floors; reference charges for 12.",
    46: "The stated shortage conflicts with having 25 sprigs for the 20 plates described; further customers are unspecified.",
}
ADAPTER = RUN / "e1-train/adapter"
BATCH = 8
MAX = 512


def write_new(path, d):
    with path.open("x") as f:
        json.dump(d, f, indent=2)


def main():
    drawn = list(records(OUT / "fresh-draw.jsonl"))
    assert len(drawn) == 48 and len({r["id"] for r in drawn}) == 48
    rows = [r for r in drawn if r["i"] not in EXCLUDE]
    assert len(rows) == 40
    write_new(
        OUT / "fresh-protocol.json",
        dict(
            dataset="official GSM8K train",
            pool=6290,
            draw_seed=2026112671,
            before_generation_excluded=[
                dict(i=r["i"], id=r["id"], reason=EXCLUDE[r["i"]])
                for r in drawn
                if r["i"] in EXCLUDE
            ],
            included=[r["id"] for r in rows],
            question_edits=0,
            checkpoints=[
                "untouched Qwen2.5-1.5B-Instruct",
                "same model with frozen formal E1 adapter",
            ],
            system=INSTRUCTION,
            decode="greedy",
            num_return_sequences=1,
            max_new_tokens=MAX,
            batch=BATCH,
            dtype="bf16",
            attention="sdpa",
            question="On the same fresh prompts how often does the verifier recover the actual declared answer under different checkpoint output styles?",
            reading="Record the final committed answer in the requested unit (convert explicitly stated equivalent units). When the final declaration conflicts with the reasoning, read the declaration. Do not repair a wrong computation or complete unfinished reasoning. Mark missing and genuinely conflicting declarations separately. No reference or checkpoint shown in reading file. Reviewer screened questions and references before generation and may infer checkpoint style.",
            comparisons=[
                "explicit project final",
                "weak whole-response",
                "unmodified Math-Verify 0.9.0",
                "blind actual declared value",
            ],
            limits="One greedy output per checkpoint per question; exploratory paired comparison on these 40 questions. This does not estimate the project's four-sample stochastic formal scores.",
        ),
    )
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA BF16 required")
    adapter_cfg = json.loads((ADAPTER / "adapter_config.json").read_text())
    assert adapter_cfg["bias"] == "none" and not adapter_cfg.get("modules_to_save")
    start = time.monotonic()
    tok = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    eos = base.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX,
        use_cache=True,
        pad_token_id=tok.pad_token_id,
        eos_token_id=eos,
    )
    model = PeftModel.from_pretrained(base, ADAPTER, is_trainable=False).eval()
    output = []
    with (OUT / "fresh-raw.jsonl").open("x") as f, torch.inference_mode():
        for arm in ("E0", "E1"):
            with model.disable_adapter() if arm == "E0" else nullcontext():
                for idx in range(0, len(rows), BATCH):
                    batch = rows[idx : idx + BATCH]
                    chats = [
                        [
                            dict(role="system", content=INSTRUCTION),
                            dict(role="user", content=r["question"]),
                        ]
                        for r in batch
                    ]
                    x = tok.apply_chat_template(
                        chats,
                        add_generation_prompt=True,
                        tokenize=True,
                        padding=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to("cuda")
                    width = x["input_ids"].shape[1]
                    assert width + MAX <= base.config.max_position_embeddings
                    y = model.generate(**x, generation_config=config)
                    assert torch.equal(y[:, :width], x["input_ids"])
                    for source, t in zip(batch, y[:, width:].tolist(), strict=True):
                        end = next((j for j, v in enumerate(t) if v in eos), None)
                        if end is None:
                            assert len(t) == MAX
                        else:
                            assert all(v == tok.pad_token_id for v in t[end + 1 :])
                        seq = t if end is None else t[:end]
                        entry = dict(
                            arm=arm,
                            id=source["id"],
                            question=source["question"],
                            completion=tok.decode(seq, skip_special_tokens=True),
                            generated_tokens=len(seq) + (end is not None),
                            finish="length" if end is None else "eos",
                        )
                        output.append(entry)
                        f.write(json.dumps(entry) + "\n")
                    f.flush()
                    print(arm, idx + len(batch), flush=True)
    random.Random(578113).shuffle(output)
    with (OUT / "fresh-read.jsonl").open("x") as f, (OUT / "fresh-key.jsonl").open("x") as k:
        for i, r in enumerate(output, 1):
            f.write(
                json.dumps(dict(i=i, question=r["question"], completion=r["completion"])) + "\n"
            )
            k.write(json.dumps(dict(i=i, id=r["id"], arm=r["arm"], finish=r["finish"])) + "\n")
    write_new(
        OUT / "fresh-run.json",
        dict(
            outputs=len(output),
            truncated=sum(r["finish"] == "length" for r in output),
            wall_seconds=time.monotonic() - start,
            gpu=torch.cuda.get_device_name(),
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        ),
    )


if __name__ == "__main__":
    main()
