"""Generate one natural G=4 group per screened matched question. No references enter model prompts."""

from importlib.metadata import version
from datetime import datetime, timezone
import json
import math
import platform
import subprocess
import time
from uuid import uuid4

from verifierlab.execution.experiment import verify_inventory
from verifierlab.execution.preflight import code_revision, require_cuda_device
from verifierlab.inputs.archive_paths import MODEL, NUMBER_WORK as OUT, RUN, records
from verifierlab.inputs.data import INSTRUCTION
from verifierlab.scoring.generate import completion_record
from verifierlab.selection.artifacts import write_json
from verifierlab.utils import REPO_ROOT, load_config
from .screen import excluded_review_ids

BATCH_QUESTIONS = 2
SEED = 2026112697


def frozen_inputs(directory):
    drawn = list(records(directory / "paired-risk-key.jsonl"))
    screen = load_config(directory / "paired-risk-screen.json")
    excluded = excluded_review_ids(screen["excluded_review_ids"], drawn)
    removed_pairs = {row["pair"] for row in drawn if row["review_id"] in excluded}
    kept_pairs = {row["pair"] for row in drawn} - removed_pairs
    if (set(screen["kept_pair_ids"]) != kept_pairs
            or set(screen["excluded_pair_ids"]) != removed_pairs):
        raise ValueError("Frozen screened pairs do not correspond to the excluded review IDs")
    return {
        "draw": drawn,
        "screen": screen,
        "protocol": load_config(directory / "paired-risk-protocol.json"),
        "secondary_protocol": load_config(directory / "paired-risk-secondary-protocol.json"),
    }


def generation_run_id(directory, contract):
    path = directory / "paired-risk-generation-inputs.json"
    batches = directory / "paired-risk-batches"
    if path.exists():
        saved = load_config(path)
        if saved["contract"] != contract:
            raise ValueError("Generation inputs have changed; use a new matched-pair workspace")
        return saved["run_id"]
    if batches.exists() and any(batches.glob("*.json*")):
        raise ValueError("Existing batches lack their generation inputs; use a new workspace")
    run_id = uuid4().hex
    write_json(path, {"run_id": run_id, "contract": contract})
    return run_id


def read_batch(path, run_id, batch_id, questions, seed):
    batch = load_config(path)
    rows = batch["responses"]
    seconds = batch["generation_seconds"]
    if (batch["run_id"] != run_id or batch["batch"] != batch_id
            or [(r["q"], r["j"]) for r in rows] != [(q, j) for q in questions for j in range(4)]
            or any(r["batch"] != batch_id or r["seed"] != seed + batch_id for r in rows)
            or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError(f"Generation batch does not match its inputs: {path}")
    return batch


def completed_rows(directory, run):
    """Read completed archived JSONL runs and provenance-bound batches from new runs."""
    batches = directory / "paired-risk-batches"
    if "batch_format" not in run:
        if any(batches.glob("*.json")):
            raise ValueError("Archived run contains batches in a different format")
        for path in sorted(batches.glob("*.jsonl")):
            yield from records(path)
        return
    saved = load_config(directory / "paired-risk-generation-inputs.json")
    inputs = frozen_inputs(directory)
    if (run["batch_format"] != 2 or run["run_id"] != saved["run_id"]
            or inputs != saved["contract"]["inputs"] or any(batches.glob("*.jsonl"))):
        raise ValueError("Completed generation and current matched-pair inputs differ")
    kept = set(inputs["screen"]["kept_pair_ids"])
    questions = [r["q"] for r in inputs["draw"] if r["pair"] in kept]
    paths = sorted(batches.glob("*.json"))
    width = saved["contract"]["batch_questions"]
    if len(paths) != run["finished_batches"] or len(paths) * width != len(questions):
        raise ValueError("Incomplete matched-pair batch inventory")
    for bid, path in enumerate(paths):
        start = bid * width
        batch = read_batch(path, run["run_id"], bid, questions[start:start + width],
                           saved["contract"]["seed"])
        yield from batch["responses"]


def verified_e1_inputs():
    """Check the exact files used by the recorded sampled E1 evaluation."""
    evaluation = load_config(RUN / "e1-test/run.json")
    policy = evaluation["policy_identity"]
    if (evaluation["stage"] != "E1_eval" or evaluation["status"] != "passed"
            or evaluation["settings"]["split"] != "test" or not evaluation["model_generation_validated"]
            or evaluation["sources"] != load_config(REPO_ROOT / "configs/sources-1.5b.json")
            or policy != load_config(RUN / "e1-train/checkpoint.json")
            or policy["stage"] != "E1" or policy["sources"] != evaluation["sources"]):
        raise ValueError("Expected the checkpoint and pinned model used by the frozen E1 evaluation")
    model_files = {name: meta["sha256"] for name, meta in evaluation["model_files"].items()}
    adapter = RUN / "e1-train/adapter"
    for directory, expected, allowed in (
        (MODEL, model_files, {".gitattributes"}), (adapter, policy["files"], set())
    ):
        actual = {p.relative_to(directory).as_posix() for p in directory.rglob("*") if p.is_file()}
        if actual - allowed != set(expected):
            raise ValueError(f"Unexpected model or adapter files in {directory}")
        verify_inventory(directory, expected)
    return evaluation, model_files, adapter


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, set_seed
    from peft import PeftModel

    inputs = frozen_inputs(OUT)
    keep = set(inputs["screen"]["kept_pair_ids"])
    qrows = [
        (r["q"], r["question"])
        for r in inputs["draw"]
        if r["pair"] in keep
    ]
    if not keep or len(qrows) != 2 * len(keep) or len({q for q, _ in qrows}) != len(qrows):
        raise ValueError("Each screened pair must have two distinct questions")
    require_cuda_device(torch)
    if (OUT / "paired-risk-run.json").exists():
        raise RuntimeError("Completed experiment already exists")
    evaluation, model_files, adapter = verified_e1_inputs()
    generation = evaluation["settings"]["generation"]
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
    # Reuse the actual sampled-test configuration, including its stopping tokens.
    conf = GenerationConfig.from_dict(evaluation["resolved_generation"])
    eos = [conf.eos_token_id] if isinstance(conf.eos_token_id, int) else conf.eos_token_id
    if (not eos or token.eos_token_id not in eos or conf.pad_token_id != token.pad_token_id
            or any(getattr(conf, key) != value for key, value in generation.items())):
        raise ValueError("Frozen E1 decoding settings disagree with tokenizer or sampling protocol")
    dependencies = ("torch", "transformers", "peft", "tokenizers", "accelerate", "safetensors")
    packages = {pkg: version(pkg) for pkg in dependencies}
    revision = code_revision(REPO_ROOT)
    if revision["dirty"]:
        raise ValueError("Matched-pair generation requires a clean code revision")
    drivers = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], text=True
    ).splitlines()
    contract = dict(
        inputs=inputs, system_prompt=INSTRUCTION, base=evaluation["sources"]["model"]["revision"],
        model_files=model_files, adapter_files=evaluation["policy_identity"]["files"], code=revision["commit"],
        packages=packages, python=platform.python_version(), cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
        drivers=sorted(set(drivers)), generation=conf.to_dict(), dtype="bfloat16", attention="sdpa",
        seed=SEED, batch_questions=BATCH_QUESTIONS,
    )
    run_id = generation_run_id(OUT, contract)
    batch_dir = OUT / "paired-risk-batches"
    batch_dir.mkdir(exist_ok=True)
    expected_paths = {f"{bid:03d}.json" for bid in range(len(qrows) // BATCH_QUESTIONS)}
    if {p.name for p in batch_dir.glob("*.json*")} - expected_paths:
        raise ValueError("Unexpected or legacy files in the generation batch directory")
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to("cuda")
    model = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
    batches = []
    for off in range(0, len(qrows), BATCH_QUESTIONS):
        batch = qrows[off : off + BATCH_QUESTIONS]
        bid = off // BATCH_QUESTIONS
        questions = [q for q, _ in batch]
        expected = [(q, j) for q in questions for j in range(4)]
        finals = batch_dir / f"{bid:03d}.json"
        if finals.exists():
            batches.append(read_batch(finals, run_id, bid, questions, SEED))
            continue
        torch.cuda.synchronize()
        started = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        set_seed(SEED + bid)
        chats = [
            [dict(role="system", content=INSTRUCTION), dict(role="user", content=question)]
            for _, question in batch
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
        torch.cuda.synchronize()
        result = dict(run_id=run_id, batch=bid, responses=out,
                      generation_seconds=time.monotonic() - started,
                      peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=torch.cuda.max_memory_reserved())
        write_json(finals, result)
        batches.append(result)
        print(
            f"batch {bid + 1}/{len(expected_paths)} rows={len(out)} seconds={result['generation_seconds']:.1f}",
            flush=True,
        )
    out = [r for result in batches for r in result["responses"]]
    assert len(out) == len(qrows) * 4 and len({(r["q"], r["j"]) for r in out}) == len(out)
    run = dict(
        run_id=run_id,
        batch_format=2,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        pairs=len(keep),
        questions=len(qrows),
        responses=len(out),
        truncated=sum(r["truncated"] for r in out),
        tokens=sum(r["generated_tokens"] for r in out),
        gpu=torch.cuda.get_device_name(),
        peak_allocated_bytes=max(b["peak_allocated_bytes"] for b in batches),
        peak_reserved_bytes=max(b["peak_reserved_bytes"] for b in batches),
        package_versions=packages,
        data_directory=str(batch_dir),
        base=str(MODEL),
        adapter=str(RUN / "e1-train/adapter"),
        generation=generation,
        resolved_generation=conf.to_dict(),
        dtype="bfloat16",
        batch_questions=BATCH_QUESTIONS,
        sampling_seed_base=SEED,
        batch_generation_seconds=sum(b["generation_seconds"] for b in batches),
        finished_batches=len(batches),
    )
    write_json(OUT / "paired-risk-run.json", run)
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()
