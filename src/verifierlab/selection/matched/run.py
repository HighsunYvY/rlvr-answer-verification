"""Run the E6a matched-pair stages around the independent answer review."""

import fcntl
import os
import subprocess
import sys
from pathlib import Path

from verifierlab.inputs.archive_paths import DATA_DISK, NUMBER_WORK, WORK
from verifierlab.utils import REPO_ROOT, load_config
from .generate import completed_rows


def interpreter(variable: str, default: Path) -> str:
    value = os.environ.get(variable) or str(default)
    # Anchor relative paths before changing the child's cwd; keep venv symlinks intact.
    return str(Path.cwd() / value) if os.sep in value else value


def run_stages(lock_fd: int) -> None:
    train = interpreter(
        "VERIFIERLAB_TRAIN_PYTHON", DATA_DISK / "verifierlab-20261122/env/bin/python"
    )
    grader = interpreter(
        "VERIFIERLAB_GRADER_PYTHON",
        DATA_DISK / "verifierlab-number-controls-20261126-nSmUAs/grader-env/bin/python",
    )
    env = os.environ.copy()
    env.update(
        VERIFIERLAB_DATA_DISK=str(DATA_DISK),
        VERIFIERLAB_STUDY_WORK=str(WORK),
        PYTHONPATH=os.pathsep.join(filter(None, (str(REPO_ROOT / "src"), env.get("PYTHONPATH")))),
        PYTHONDONTWRITEBYTECODE="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    temp = NUMBER_WORK / "tmp"
    for key, path in (
        ("TMPDIR", temp),
        ("XDG_CACHE_HOME", temp / "cache"),
        ("CUDA_CACHE_PATH", temp / "cuda"),
        ("HF_HOME", temp / "hf"),
        ("TRITON_CACHE_DIR", temp / "triton"),
    ):
        path.mkdir(parents=True, exist_ok=True)
        env[key] = str(path)

    def run_if_needed(python: str, module: str, *outputs: str) -> None:
        if all((NUMBER_WORK / name).is_file() for name in outputs):
            return
        subprocess.run(
            [python, "-B", "-u", "-m", f"verifierlab.selection.matched.{module}"],
            cwd=NUMBER_WORK,
            env=env,
            check=True,
            # An active child must keep the work directory locked if the parent exits.
            pass_fds=(lock_fd,),
        )

    run_if_needed(train, "screen", "paired-risk-screen.json")
    generation_report = NUMBER_WORK / "paired-risk-run.json"
    if generation_report.is_file():
        report = load_config(generation_report)
        if sum(1 for _ in completed_rows(NUMBER_WORK, report)) != report["responses"]:
            raise ValueError("Saved matched-pair responses differ from the generation report")
    else:
        run_if_needed(train, "generate", "paired-risk-run.json")
    run_if_needed(
        grader, "audit", "paired-risk-scored-preaudit.jsonl",
        "paired-risk-answer-review.jsonl", "paired-risk-answer-key.jsonl",
    )
    if not (NUMBER_WORK / "paired-risk-answer-adjudicated.jsonl").is_file():
        print("Anonymous answer packet ready. Run this command again after adjudication.")
        return
    run_if_needed(grader, "score", "paired-risk-by-group.jsonl", "paired-risk-results.json")
    run_if_needed(grader, "response_metrics", "paired-risk-response-metrics.json")
    print(f"Matched-pair results are available in {NUMBER_WORK}.")


def main() -> int:
    if not os.environ.get("VERIFIERLAB_DATA_DISK") or not DATA_DISK.is_dir():
        print("Set VERIFIERLAB_DATA_DISK to the data disk with the snapshots.", file=sys.stderr)
        return 2
    inputs = ("paired-risk-protocol.json", "paired-risk-key.jsonl")
    if not all((NUMBER_WORK / name).is_file() for name in inputs):
        print(f"Prepare the matched-pair protocol and draw in {NUMBER_WORK}.", file=sys.stderr)
        return 2
    screening = ("paired-risk-screen.json", "paired-risk-screen-decisions.json")
    if not any((NUMBER_WORK / name).is_file() for name in screening):
        print(f"Provide paired-risk-screen-decisions.json in {NUMBER_WORK}.", file=sys.stderr)
        return 2
    with (NUMBER_WORK / "paired-risk-run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"A matched-pair run is already active in {NUMBER_WORK}.", file=sys.stderr)
            return 3
        try:
            run_stages(lock.fileno())
        except subprocess.CalledProcessError as error:
            return error.returncode if error.returncode > 0 else 128 - error.returncode
    return 0


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
