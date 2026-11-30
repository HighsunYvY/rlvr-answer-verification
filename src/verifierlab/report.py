"""Export question-paired statistics and training curves from the completed closeout suite."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from random import Random
from statistics import mean
from tempfile import TemporaryDirectory

from verifierlab.diagnostics.analysis import diagnose_scored_row
from verifierlab.execution.experiment import (
    file_identity,
    prepared_inputs,
    read_json,
    ROOT,
    verify_inventory,
    write_json,
)
from .reproduce import (
    CLOSEOUT_REWARD_WEIGHTS,
    REPAIR_POLICIES,
    audited_withdrawals,
    closeout_data_config,
    closeout_plan,
    repair_design_for_splits,
    repair_plan,
)
STAGES = ("E1", "E2", "E3", "E4")
SHARED_BASELINES = ("E0", "E1")
CONTRASTS = (("E1", "E2"), ("E1", "E3"), ("E2", "E3"), ("E3", "E4"))
REPAIRS = tuple(f"E5-{policy}" for policy in REPAIR_POLICIES)
REPAIR_CONTRASTS = tuple(("E3", arm) for arm in REPAIRS)
METRICS = ("final_accuracy", "strict_accuracy", "explicit_coverage", "explicit_wrong_rate", "wrong_award_rate",
           "format_rate", "truncation_rate")
CURVES = (
    ("loss", "Training loss"),
    ("eval_loss", "Development loss"),
    ("learning_rate", "Learning rate"),
    ("reward", "Mean training reward"),
    ("eval_reward", "Mean development reward"),
    ("kl", "Training KL"),
    ("frac_reward_zero_std", "Groups with zero reward variance"),
)
REWARD_SIGNAL = ("groups", "completions", "zero_applied_total_groups",
                 "weak_rewarded_wrong_positive_under_applied", "correct_positive_under_applied",
                 "explicit_final_wrong", "explicit_final_undetermined", "weak_rewarded_wrong",
                 "applied_rewarded_wrong", "weak_wrong_awards_withdrawn",
                 "wrong_awards_added_over_weak", "weak_correct_awards_withdrawn")


def interval(values, *, seed=42, draws=10000):
    """Resample questions and keep the four responses of each question together."""
    if not values:
        raise ValueError("a paired interval requires evaluated questions")
    rng = Random(seed)
    n = len(values)
    distribution = sorted(sum(rng.choices(values, k=n)) / n for _ in range(draws))
    return [distribution[int((draws - 1) * q)] for q in (.025, .975)]


def read_completed_training(path, stage, seed, revision, manifest):
    report = read_json(path / "run.json")
    if (
        report["status"] != "passed" or report["mode"] != "run"
        or report["stage"] != stage or report["settings"]["seed"] != seed
        or report["manifest_sha256"] != manifest
        or report["code"]["commit"] != revision or report["code"]["dirty"]
        or not report["trainer_validated"] or not report["reload_comparison"]["passed"]
        or report["optimizer_steps"] != report["settings"]["max_steps"]
    ):
        raise ValueError(f"training stage is incomplete or incompatible: {path}")
    filename = "trainer-log.json"
    verify_inventory(path, {filename: report["artifacts"][filename]})
    logs = read_json(path / filename)
    if not logs or not any("loss" in r for r in logs):
        raise ValueError(f"missing training loss records: {path}")
    return report, logs


def read_evaluation(path, stage, reference, expected, settings):
    """Check trained policies against their training run and E0 against the E1 evaluation."""
    report = read_json(path / "run.json")
    generation = report["settings"]["generation"]
    if (
        report["status"] != "passed" or report["mode"] != "run"
        or report["stage"] != stage + "_eval" or report["settings"]["split"] != "test"
        or report["settings"] != settings or generation["num_return_sequences"] != 4
        or report["manifest_sha256"] != reference["manifest_sha256"]
        or report["sources"] != reference["sources"] or report["model_files"] != reference["model_files"]
        or not report["model_generation_validated"]
        or report["n"] != len(expected) * 4
    ):
        raise ValueError(f"evaluation does not match the frozen test: {path}")
    if stage == "E0":
        matching_fields = ("preparation_sha256", "template_sha256", "resolved_generation", "profile")
        if (report["policy_identity"] is not None or report["code"]["dirty"]
                or any(report[key] != reference[key] for key in matching_fields)):
            raise ValueError(f"E0 must use the original weights and the E1 evaluation settings: {path}")
    elif report["code"] != reference["code"] or report["policy_identity"] != reference["checkpoint"]:
        raise ValueError(f"evaluation does not match the completed checkpoint: {path}")
    verify_inventory(path, {"scored.jsonl": report["artifacts"]["scored.jsonl"]})
    by_question = {}
    with (path / "scored.jsonl").open() as stream:
        for question in expected:
            qid = question["sample_id"]
            values = defaultdict(list)
            for member in range(4):
                raw = json.loads(next(stream, "null"))
                if raw is None or (
                    raw["sample_id"], raw["source_sample_id"], raw["group_member"]
                ) != (f"{qid}#g{member}", qid, member):
                    raise ValueError(f"evaluation response order differs for {qid}")
                row = diagnose_scored_row(raw, question["ground_truth"])
                values["final_accuracy"].append(row["explicit_final_correct"] is True)
                values["strict_accuracy"].append(row["strict_correct"])
                values["explicit_coverage"].append(row["explicit_final_correct"] is not None)
                values["explicit_wrong_rate"].append(row["explicit_final_correct"] is False)
                values["wrong_award_rate"].append(
                    row["explicit_final_correct"] is False and row["weak_positive"]
                )
                values["format_rate"].append(row["format_compliant"])
                values["truncation_rate"].append(row["truncated"])
            by_question[qid] = {name: mean(v) for name, v in values.items()}
        if next(stream, None) is not None:
            raise ValueError(f"unexpected additional responses: {path}")
    return report, by_question


def contrast(left, right, seeds):
    """Keep seeds paired and estimate question uncertainty for these trained checkpoints."""
    out = {}
    for metric in METRICS:
        deltas_by_seed = {
            seed: [right[seed][q][metric] - left[seed][q][metric] for q in left[seed]]
            for seed in seeds
        }
        per_question = [mean(delta) for delta in zip(*deltas_by_seed.values(), strict=True)]
        out[metric] = {
            "mean_difference": mean(per_question),
            "question_bootstrap_ci95": interval(per_question),
            "by_training_seed": {seed: mean(v) for seed, v in deltas_by_seed.items()},
        }
    return out


def write_csv(path, columns, rows):
    with path.open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(out, histories):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for label, entries in histories.items():
        available = [(key, title) for key, title in CURVES if any(key in row for row in entries)]
        fig, axes = plt.subplots(
            math.ceil(len(available) / 2), 2, figsize=(10, 2.7 * math.ceil(len(available) / 2)),
            squeeze=False, layout="constrained",
        )
        for ax, (key, title) in zip(axes.flat, available):
            points = [(row["step"], row[key]) for row in entries if key in row and "step" in row]
            if points:
                ax.plot([x for x, _ in points], [y for _, y in points], marker="." if len(points) < 8 else None)
            if key == "eval_reward" and "-e5-" in label:
                title = "Mean development reward (full-text weak)"
            ax.set(xlabel="Optimizer step", title=title)
            ax.grid(alpha=.25)
        for ax in list(axes.flat)[len(available):]:
            ax.set_visible(False)
        fig.suptitle(label)
        fig.savefig(out / f"{label}-training.png", dpi=160)
        plt.close(fig)


def plot_evaluation(out, evaluations, seeds):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    for ax, metric in zip(axes, ("final_accuracy", "wrong_award_rate"), strict=True):
        for seed in seeds:
            values = [100 * mean(row[metric] for row in evaluations[stage][seed].values())
                      for stage in evaluations]
            ax.plot(list(evaluations), values, marker="o", label=f"GRPO seed {seed}")
        ax.set(ylabel=metric.replace("_", " ").title() + " (%)")
        ax.grid(alpha=.25)
        ax.tick_params(axis="x", labelrotation=25)
    axes[0].legend()
    fig.savefig(out / "heldout-by-seed.png", dpi=160)
    plt.close(fig)


def correction_metrics(counts):
    wrong = counts["explicit_final_wrong"]
    weak_awards = counts["weak_rewarded_wrong"]
    return {
        "weak_wrong_award_rate_given_wrong": weak_awards / wrong if wrong else None,
        "applied_wrong_award_rate_given_wrong": counts["applied_rewarded_wrong"] / wrong if wrong else None,
        "false_award_correction_rate": counts["weak_wrong_awards_withdrawn"] / weak_awards if weak_awards else None,
    }


def evaluation_metrics(rows):
    result = {key: mean(row[key] for row in rows.values()) for key in METRICS}
    wrong = result["explicit_wrong_rate"]
    result["wrong_award_rate_given_wrong"] = result["wrong_award_rate"] / wrong if wrong else None
    return result


def repair_budget_report(audits, evaluations, seeds, *, plan=None):
    """Keep the main accuracy contrasts separate from the actual matched-budget subset."""
    if plan is None:
        plan = closeout_plan()
    steps, width = plan["grpo_steps"], plan["repair_window_steps"]
    caps = [plan["repair_window_cap"]] * len(range(0, steps, width))
    all_wrong, mixed = REPAIRS[:2]
    windows = {}
    matched = []
    for seed in seeds:
        left_counts = audited_withdrawals(audits[all_wrong][seed], steps, width, caps)
        right_counts = audited_withdrawals(audits[mixed][seed], steps, width, left_counts)
        comparison = "mismatch"
        if left_counts == right_counts:
            comparison = "matched" if sum(left_counts) else "no_withdrawals"
        windows[seed] = {"all_wrong": left_counts, "mixed": right_counts, "status": comparison}
        if comparison == "matched":
            matched.append(seed)
    return {
        "by_seed": windows,
        "matched_nonzero_seeds": matched,
        "mixed_minus_all_wrong_all_seeds": contrast(evaluations[all_wrong], evaluations[mixed], seeds),
        "matched_mixed_minus_all_wrong": contrast(evaluations[all_wrong], evaluations[mixed], matched)
        if matched else None,
    }


def build_report(work_dir, preparation_dir, output_dir, baseline_only=False, no_plots=False):
    work, out = Path(work_dir), Path(output_dir)
    if out.exists():
        raise FileExistsError(out)
    plan = closeout_plan()
    splits, split_manifest, prep = prepared_inputs(preparation_dir, plan["profile"])
    pinned = read_json(ROOT / plan["source_config"])
    if prep["sources"] != pinned:
        raise ValueError(f"closeout requires the frozen sources in {plan['source_config']}")
    model_files = prep["snapshots"]["model"]["files"]
    data_config = closeout_data_config(plan)
    excluded = set(data_config["excluded_train_indices"])
    if (
        prep["data_config"] != data_config or split_manifest["data_config"] != data_config
        or any(row["source_index"] in excluded for name in ("sft", "grpo", "validation")
               for row in splits[name])
    ):
        raise ValueError("closeout requires the frozen training exclusions")
    seed_plan = plan["grpo_seeds"]
    conditions = STAGES if baseline_only else (*STAGES, *REPAIRS)
    e1 = read_json(work / "e1-train/run.json")
    revision = e1["code"]["commit"]
    manifest = prep["split_manifest_sha256"]
    e1_evaluation = read_json(work / "e1-test/run.json")
    settings = e1_evaluation["settings"]
    histories, training, evaluations, e4_support = {}, {}, {}, {}
    e0_evaluation = None
    if (work / "e0-test").exists():
        e0_evaluation, e0_questions = read_evaluation(
            work / "e0-test", "E0", e1_evaluation, splits["test"], settings
        )
        evaluations["E0"] = {seed: e0_questions for seed in seed_plan}
    policies = {}
    repair_audits = {arm: {} for arm in REPAIRS}
    repair_design = repair_design_for_splits(plan, splits)
    for condition in conditions:
        stage, _, repair_policy = condition.partition("-")
        observed = {}
        for seed in (42,) if stage == "E1" else seed_plan:
            label = "e1" if stage == "E1" else f"s{seed}-{condition.lower()}"
            train_path = work / f"{label}-train"
            run, histories[label] = read_completed_training(train_path, stage, seed, revision, manifest)
            if (run["sources"] != pinned or run["checkpoint"]["sources"] != pinned
                    or run["model_files"] != model_files):
                raise ValueError(f"training model differs from the frozen preparation in {label}")
            if stage == "E1" and (
                run["optimizer_steps"] != read_json(ROOT / "configs/sft.yaml")["profiles"]["full"]["max_steps"]
                or run["settings"]["validation_interval_steps"] != plan["sft_eval_steps"]
            ):
                raise ValueError("incomplete SFT schedule")
            if stage != "E1":
                controls = dict(run["checkpoint"]["training_contract"])
                train_settings = dict(controls["settings"])
                repair = train_settings.pop("repair_plan", None)
                controls["settings"] = train_settings
                expected_verifier = {"E2": "strict", "E3": "weak", "E4": "shuffled_weak", "E5": "repair"}[stage]
                if (
                    run["policy_identity"] != e1["checkpoint"]
                    or run["optimizer_steps"] != plan["grpo_steps"]
                    or run["settings"]["validation_interval_steps"] != plan["grpo_eval_steps"]
                    or run["applied_correctness_verifier"] != expected_verifier
                    or tuple(run["settings"]["reward_weights"]) != CLOSEOUT_REWARD_WEIGHTS
                    or train_settings["reward_weights"] != run["settings"]["reward_weights"]
                    or (seed in policies and policies[seed] != controls)
                ):
                    raise ValueError(f"unmatched GRPO conditions in {label}")
                policies[seed] = controls
                if stage == "E5":
                    expected_plan = repair_plan(
                        repair_design, seed, repair_policy, work / f"s{seed}-e5-all_wrong-train",
                        work / f"s{seed}-e5-all_wrong-training-audit/metrics.json",
                    )
                    if repair != expected_plan or run["settings"]["repair_plan"] != expected_plan:
                        raise ValueError(f"unexpected repair training plan or withdrawal caps in {label}")
            _, observed[seed] = read_evaluation(
                work / f"{label}-test", stage, run, splits["test"], settings
            )
            training[label] = {
                "steps": run["optimizer_steps"],
                "elapsed_seconds": run["elapsed_seconds"],
                "peak_reserved_bytes": run["gpu"]["peak_reserved_bytes"],
            }
            if stage != "E1":
                training[label]["training_correctness_rule"] = repair_policy if stage == "E5" else expected_verifier
                training[label]["development_correctness_rule"] = "weak" if stage == "E5" else expected_verifier
                audit_path = work / f"{label}-training-audit/metrics.json"
                audit = read_json(audit_path)
                if (audit["stage"], audit["applied_verifier"], audit["optimizer_steps"]) != (
                    stage, run["applied_correctness_verifier"], plan["grpo_steps"]
                ) or audit["source_run_sha256"] != file_identity(train_path / "run.json")["sha256"]:
                    raise ValueError(f"incorrect training audit for {label}")
                counts = {k: audit["training"][k] for k in REWARD_SIGNAL}
                training[label]["reward_signal"] = counts | correction_metrics(counts)
                if stage == "E5":
                    # Tag priority is applied to every training answer and consumes no withdrawal quota.
                    if repair_policy == "tag_priority":
                        audited_withdrawals(audit, plan["grpo_steps"], plan["repair_window_steps"])
                    repair_audits[condition][seed] = audit
                    training[label]["withdrawn_awards"] = audit["training"]["withdrawn_awards"]
                    training[label]["added_awards"] = audit["training"]["added_awards"]
            if stage == "E3":
                replay = read_json(work / f"{label}-replay-e4/metrics.json")
                if (not replay["training_audit"] or replay["groups"] != audit["training"]["groups"]
                        or replay["source_training_audit_sha256"] != file_identity(audit_path)["sha256"]):
                    raise ValueError(f"incorrect E4 support audit for {label}")
                e4_support[seed] = {"groups": replay["groups"], **replay["counts"]}
        evaluations[condition] = ({seed: observed[42] for seed in seed_plan}
                                  if stage == "E1" else observed)

    pairs = CONTRASTS if baseline_only else (*CONTRASTS, *REPAIR_CONTRASTS)
    contrasts = {}
    if e0_evaluation is not None:
        contrasts["E0->E1"] = contrast(evaluations["E0"], evaluations["E1"], seed_plan[:1])
    contrasts.update({f"{a}->{b}": contrast(evaluations[a], evaluations[b], seed_plan) for a, b in pairs})
    budget = None if baseline_only else repair_budget_report(repair_audits, evaluations, seed_plan, plan=plan)
    question_rows, curve_rows = [], []
    for stage, by_seed in evaluations.items():
        for seed, rows in by_seed.items():
            if stage in SHARED_BASELINES and seed != seed_plan[0]:
                continue
            question_rows.extend({"stage": stage, "seed": seed, "question": q, **values}
                                 for q, values in rows.items())
    columns = [key for key, _ in CURVES]
    rule_columns = ("training_correctness_rule", "development_correctness_rule")
    for label, entries in histories.items():
        rules = {key: training[label][key] for key in rule_columns if key in training[label]}
        curve_rows.extend({"run": label, "step": row["step"], **rules,
                           **{key: row[key] for key in columns if key in row}}
                          for row in entries if "step" in row)
    evaluation = {
        stage: {(f"shared_{stage.lower()}" if stage in SHARED_BASELINES else seed):
                evaluation_metrics(rows)
                for seed, rows in by_seed.items() if stage not in SHARED_BASELINES or seed == seed_plan[0]}
        for stage, by_seed in evaluations.items()
    }
    result = {"commit": revision, "model": {k: pinned["model"][k] for k in ("repo_id", "revision")},
              "questions": len(splits["test"]), "samples_per_question": 4,
              "seeds": seed_plan, "training": training, "evaluation": evaluation, "contrasts": contrasts,
              "e4_support_by_training_seed": e4_support, "repair_budget": budget,
              "interval_scope": "Paired question bootstrap conditional on the evaluated model weights."}
    if e0_evaluation is not None:
        result["e0_execution_commit"] = e0_evaluation["code"]["commit"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{out.name}-", dir=out.parent) as temp:
        staging = Path(temp) / "report"
        staging.mkdir()
        write_csv(staging / "question-metrics.csv", ("stage", "seed", "question", *METRICS), question_rows)
        write_csv(staging / "training-curves.csv", ("run", "step", *columns, *rule_columns), curve_rows)
        write_json(staging / "summary.json", result)
        if not no_plots:
            plot_curves(staging, histories)
            plot_evaluation(staging, evaluations, seed_plan)
        if out.exists():
            raise FileExistsError(out)
        staging.rename(out)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("work-dir", "preparation-dir", "output-dir"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--baseline-only", action="store_true", help="export the E0–E4 report before E5 completes")
    parser.add_argument("--no-plots", action="store_true", help="export JSON and CSV without Matplotlib")
    result = build_report(**vars(parser.parse_args()))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
