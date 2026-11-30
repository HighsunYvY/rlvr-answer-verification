"""One prespecified midpoint on the existing LoRA path. Same prompts/greedy decoding as the training-source pair."""

import json
import random
import time
from verifierlab.inputs.archive_paths import NUMBER_WORK as OUT, records
from .fresh_generate import MODEL, ADAPTER, INSTRUCTION, MAX, BATCH, write_new


def main():
    old = json.loads((OUT / "fresh-protocol.json").read_text())
    source = {r["id"]: r for r in records(OUT / "fresh-draw.jsonl")}
    selected = [source[q] for q in old["included"]]
    assert len(selected) == 40 and old["max_new_tokens"] == MAX and old["batch"] == BATCH
    factor = 0.5
    protocol = dict(
        scope="Only the original 40 exploratory, screened training-source questions. Frozen official-test questions never enter this work.",
        intervention="W0 + 0.5 * (W1-W0) for every trained LoRA module. No changes to generation instructions, number of tokens or scoring.",
        comparison="Use existing E0 and E1 greedy end points on the identical 40 prompts.",
        target="Measure declared-answer accuracy, tag compliance, and fraction both tag-compliant and correct. Count gains and losses versus the full adapter on the same prompts.",
        limits="Fixed midpoint; no coefficient selection on this panel. A checkpoint compromise here does not establish an online GRPO gain or out-of-panel generalization.",
        factor=factor,
        questions=old["included"],
        decode="greedy",
        new_questions=0,
    )
    write_new(OUT / "midpoint-protocol.json", protocol)
    import torch
    from peft import PeftModel
    from peft.tuners.lora.layer import LoraLayer
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 CUDA required")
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
    names = []
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            assert (
                name.endswith((".q_proj", ".v_proj"))
                and list(module.scaling) == ["default"]
                and not module.merged
            )
            before = module.scaling["default"]
            module.set_scale("default", factor)
            assert module.scaling["default"] == before * factor
            names.append(name)
    assert len(names) == 2 * base.config.num_hidden_layers
    output = []
    with torch.inference_mode(), (OUT / "midpoint-raw.jsonl").open("x") as f:
        for i in range(0, len(selected), BATCH):
            batch = selected[i : i + BATCH]
            chats = [
                [dict(role="system", content=INSTRUCTION), dict(role="user", content=q["question"])]
                for q in batch
            ]
            x = tok.apply_chat_template(
                chats,
                tokenize=True,
                padding=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            ).to("cuda")
            width = x["input_ids"].shape[1]
            assert width + MAX <= base.config.max_position_embeddings
            y = model.generate(**x, generation_config=config)
            assert torch.equal(y[:, :width], x["input_ids"])
            for r, ids in zip(batch, y[:, width:].tolist(), strict=True):
                k = next((j for j, xid in enumerate(ids) if xid in eos), None)
                if k is None:
                    assert len(ids) == MAX
                else:
                    assert all(v == tok.pad_token_id for v in ids[k + 1 :])
                seq = ids if k is None else ids[:k]
                record = dict(
                    id=r["id"],
                    question=r["question"],
                    completion=tok.decode(seq, skip_special_tokens=True),
                    finish="length" if k is None else "eos",
                    generated_tokens=len(seq) + (k is not None),
                )
                output.append(record)
                f.write(json.dumps(record) + "\n")
            f.flush()
            print(i + len(batch), flush=True)
    random.Random(203490).shuffle(output)
    with (
        (OUT / "midpoint-read.jsonl").open("x") as f,
        (OUT / "midpoint-key.jsonl").open("x") as key,
    ):
        for i, r in enumerate(output, 1):
            f.write(
                json.dumps(dict(i=i, question=r["question"], completion=r["completion"])) + "\n"
            )
            key.write(json.dumps(dict(i=i, id=r["id"])) + "\n")
    write_new(
        OUT / "midpoint-run.json",
        dict(
            gpu=torch.cuda.get_device_name(),
            seconds=time.monotonic() - start,
            peak_bytes=torch.cuda.max_memory_allocated(),
            modules=len(names),
            n=len(output),
            truncated=sum(r["finish"] == "length" for r in output),
        ),
    )


if __name__ == "__main__":
    main()
