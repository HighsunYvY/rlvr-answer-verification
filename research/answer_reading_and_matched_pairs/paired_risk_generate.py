"""Generate one natural G=4 group per screened matched question. No references enter model prompts."""

from importlib.metadata import version
from datetime import datetime, timezone
import json
import time
from number_controls import OUT, RUN, records
from study_paths import MODEL as MODEL
from verifierlab.data import INSTRUCTION
from verifierlab.generate import completion_record

BATCH_QUESTIONS = 2
SEED = 2026112697


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
    from peft import PeftModel

    screen = json.loads((OUT / "paired-risk-screen.json").read_text())
    keep = set(screen["kept_pair_ids"])
    qrows = [
        (r["review_id"], r["q"], r["question"])
        for r in records(OUT / "paired-risk-key.jsonl")
        if r["pair"] in keep
    ]
    assert len(qrows) == 2 * len(keep) and len({q for _, q, _ in qrows}) == len(qrows)
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    if (OUT / "paired-risk-run.json").exists():
        raise RuntimeError("Completed experiment already exists")
    started = time.monotonic()
    generation = json.loads((RUN / "e1-test/run.json").read_text())["settings"]["generation"]
    assert generation == dict(
        do_sample=True,
        max_new_tokens=512,
        num_return_sequences=4,
        temperature=0.8,
        top_p=0.95,
        top_k=None,
    )
    token = AutoTokenizer.from_pretrained(
        MODEL, local_files_only=True, trust_remote_code=False, padding_side="left"
    )
    if token.pad_token_id is None:
        token.pad_token = token.eos_token
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    eos = base.generation_config.eos_token_id
    eos = [eos] if isinstance(eos, int) else list(eos)
    conf = GenerationConfig(
        **generation, num_beams=1, use_cache=True, pad_token_id=token.pad_token_id, eos_token_id=eos
    )
    model = PeftModel.from_pretrained(base, RUN / "e1-train/adapter", is_trainable=False).eval()
    batch_dir = OUT / "paired-risk-batches"
    batch_dir.mkdir(exist_ok=True)
    first = time.monotonic()
    for off in range(0, len(qrows), BATCH_QUESTIONS):
        batch = qrows[off : off + BATCH_QUESTIONS]
        bid = off // BATCH_QUESTIONS
        expected = [(q, j) for _, q, _ in batch for j in range(4)]
        finals = batch_dir / f"{bid:03d}.jsonl"
        if finals.exists():
            assert [(r["q"], r["j"]) for r in records(finals)] == expected
            continue
        set_seed(SEED + bid)
        chats = [
            [dict(role="system", content=INSTRUCTION), dict(role="user", content=question)]
            for _, _, question in batch
        ]
        x = token.apply_chat_template(
            chats,
            add_generation_prompt=True,
            tokenize=True,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        width = x["input_ids"].shape[1]
        assert width + 512 <= model.config.max_position_embeddings
        with torch.inference_mode():
            y = model.generate(**x, generation_config=conf)
        assert len(y) == len(expected) and torch.equal(
            y[:, :width], x["input_ids"].repeat_interleave(4, dim=0)
        )
        out = []
        for (q, j), seq, k in zip(
            expected, y[:, width:].tolist(), range(len(expected)), strict=True
        ):
            r = completion_record(
                q, seq, token, eos, 512, int(x["attention_mask"][k // 4].sum().item())
            )
            out.append(
                dict(
                    q=q,
                    j=j,
                    batch=bid,
                    seed=SEED + bid,
                    completion=r["completion"],
                    generated_tokens=r["generated_tokens"],
                    truncated=r["truncated"],
                    eos=r["eos_token_id"],
                    prompt_tokens=r["prompt_tokens"],
                )
            )
        tmp = batch_dir / f"{bid:03d}.partial"
        with tmp.open("w") as f:
            for r in out:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(finals)
        print(
            f"batch {bid + 1}/{len(qrows) // 2} rows={len(out)} elapsed={time.monotonic() - first:.1f}",
            flush=True,
        )
    out = [r for file in sorted(batch_dir.glob("*.jsonl")) for r in records(file)]
    assert len(out) == len(qrows) * 4 and len({(r["q"], r["j"]) for r in out}) == len(out)
    run = dict(
        finished_utc=datetime.now(timezone.utc).isoformat(),
        pairs=len(keep),
        questions=len(qrows),
        responses=len(out),
        truncated=sum(r["truncated"] for r in out),
        tokens=sum(r["generated_tokens"] for r in out),
        gpu=torch.cuda.get_device_name(),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=torch.cuda.max_memory_reserved(),
        package_versions={pkg: version(pkg) for pkg in ("torch", "transformers", "peft")},
        data_directory=str(batch_dir),
        base=str(MODEL),
        adapter=str(RUN / "e1-train/adapter"),
        generation=generation,
        dtype="bfloat16",
        batch_questions=2,
        sampling_seed_base=SEED,
        execution_seconds=time.monotonic() - started,
        finished_batches=len(list(batch_dir.glob("*.jsonl"))),
    )
    with (OUT / "paired-risk-run.json").open("x") as f:
        json.dump(run, f, indent=2)
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()
