#!/usr/bin/env python3
"""Independent, read-only completion audit for Tool-L2P-Faithful runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from datetime import datetime
from pathlib import Path

import torch


STAGES = ("base", "task1", "task2", "task3")
EXPECTED = {
    "base": (0, 11111, 11112, 5),
    "task1": (11112, 11751, 11752, 10),
    "task2": (11752, 12391, 12392, 10),
    "task3": (12392, 13034, 13035, 10),
}
METRICS = ("recall@1", "recall@3", "recall@5", "ndcg@1", "ndcg@3", "ndcg@5", "mrr")


def read_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    checks = {}

    def check(name, condition, evidence):
        checks[name] = {"passed": bool(condition), "evidence": evidence}

    config = read_json(run_dir / "config.json")
    history = read_json(run_dir / "training_history.json")
    classifier = read_json(run_dir / "classifier_stats.json")
    data = read_json(run_dir / "data_audit.json")
    metrics = read_json(run_dir / "metrics.json")
    prompt = read_json(run_dir / "prompt_usage.json")
    routing_path = run_dir / "prompt_routing_drift.json"
    routing = read_json(routing_path) if routing_path.exists() else None

    expected_protocol = {
        "classifier_initialization": "kaiming_uniform",
        "pool_size": 50,
        "top_k": 4,
        "prompt_length": 10,
        "pull_constraint_coefficient": 0.5,
        "prompt_frequency_loss_coefficient": 0.1,
        "prompt_frequency_temperature": 0.07,
        "prompt_frequency_max_usage_fraction": 0.1,
        "weight_decay": 0.0,
    }
    method_name = config.get("method_name")
    training_ce_scope = config.get("training_ce_scope")
    allowed_methods = {"Tool-L2P-Faithful", "Tool-L2P-Faithful-CLFixed"}
    check(
        "config_protocol",
        method_name in allowed_methods
        and training_ce_scope in {"current_stage", "global_visible"}
        and
        all(config.get(key) == value for key, value in expected_protocol.items())
        and config["maximum_epochs_by_stage"].get("base") >= 5
        and all(config["maximum_epochs_by_stage"].get(stage, 0) >= 10 for stage in STAGES[1:]),
        {
            "method_name": method_name,
            "training_ce_scope": training_ce_scope,
            **{key: config.get(key) for key in expected_protocol},
        },
    )
    checkpoint_root = (run_dir / "checkpoints").resolve()
    check(
        "checkpoint_storage",
        str(checkpoint_root).startswith("/data/ptf/") and checkpoint_root.is_dir(),
        str(checkpoint_root),
    )

    previous_best = None
    for stage in STAGES:
        new_min, new_max, visible, epochs = EXPECTED[stage]
        data_row = data["stages"][stage]
        expected_ce_rows = (
            [0, visible - 1] if training_ce_scope == "global_visible" else [new_min, new_max]
        )
        check(
            f"data_{stage}",
            data_row["new_tool_id_range"] == [new_min, new_max]
            and data_row["visible_tools"] == visible
            and data_row["ce_training_global_row_range"] == expected_ce_rows
            and data_row["validation_split"]["train_validation_query_overlap"] == 0
            and data_row["official_eval_used_for_training"] is False,
            {
                "new_range": data_row["new_tool_id_range"],
                "visible": data_row["visible_tools"],
                "ce": data_row["ce_training_global_row_range"],
            },
        )
        rows = history[stage]
        losses_ok = all(
            abs(
                float(row["total_loss"])
                - float(row["ce_loss"])
                - 0.5 * float(row["pull_loss"])
                - 0.1 * float(row["prompt_frequency_loss"])
            )
            < 1e-5
            for row in rows
        )
        gradient = classifier[stage]["first_batch_classifier_row_gradients"]
        initialization = classifier[stage]["new_classifier_initialization"]
        epoch_numbers = [row["epoch"] for row in rows]
        epochs_ok = (
            epoch_numbers == list(range(1, len(epoch_numbers) + 1))
            and len(epoch_numbers) >= int(config["minimum_epochs_by_stage"].get(stage, config["minimum_epochs"]))
            and len(epoch_numbers) <= int(config["maximum_epochs_by_stage"].get(stage, config["epochs"]))
        )
        old_gradient_ok = (
            gradient["old"]["gradient_norm"] == 0
            if stage == "base" or training_ce_scope == "current_stage"
            else gradient["old"]["gradient_norm"] > 0
        )
        check(
            f"training_{stage}",
            epochs_ok
            and losses_ok
            and gradient["current"]["gradient_norm"] > 0
            and old_gradient_ok
            and gradient["future"]["gradient_norm"] == 0
            and initialization["weight_std"] > 0
            and initialization["all_weight_rows_identical"] is False,
            {
                "epochs": [row["epoch"] for row in rows],
                "loss_identity": losses_ok,
                "gradient": gradient,
                "initialization": initialization,
            },
        )

        loaded = {}
        for kind in ("best", "last"):
            path = run_dir / "checkpoints" / stage / f"{kind}.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            state = checkpoint["model_state"]
            check(
                f"checkpoint_{stage}_{kind}",
                checkpoint["method"] in allowed_methods
                and checkpoint["visible_tools"] == visible
                and tuple(state["prompt_embeddings"].shape) == (50, 10, 4096)
                and tuple(state["prompt_keys"].shape) == (50, 4096)
                and tuple(state["classifier_weight"].shape) == (visible, 4096)
                and torch.isfinite(state["classifier_weight"]).all().item()
                and torch.isfinite(state["prompt_embeddings"]).all().item()
                and torch.isfinite(state["prompt_keys"]).all().item(),
                {
                    "path": str(path.resolve()),
                    "epoch": checkpoint["epoch"],
                    "visible": checkpoint["visible_tools"],
                },
            )
            loaded[kind] = checkpoint
        if previous_best is not None:
            old_rows = previous_best["model_state"]["classifier_weight"].shape[0]
            weight_error = float(
                (
                    loaded["best"]["model_state"]["classifier_weight"][:old_rows]
                    - previous_best["model_state"]["classifier_weight"]
                )
                .abs()
                .max()
            )
            bias_error = float(
                (
                    loaded["best"]["model_state"]["classifier_bias"][:old_rows]
                    - previous_best["model_state"]["classifier_bias"]
                )
                .abs()
                .max()
            )
            check(
                f"old_classifier_rows_preserved_{stage}",
                (
                    weight_error == 0.0 and bias_error == 0.0
                    if training_ce_scope == "current_stage"
                    else (weight_error > 0.0 or bias_error > 0.0)
                ),
                {"rows": old_rows, "weight_max_error": weight_error, "bias_max_error": bias_error},
            )
        previous_best = loaded["best"]
        del loaded

    cell_count = 0
    scope_ok = True
    finite_metrics = True
    for checkpoint in STAGES:
        expected_tasks = STAGES[: STAGES.index(checkpoint) + 1]
        cells = metrics["task_wise_eval_matrix"][checkpoint]
        cell_count += len(cells)
        scope_ok &= tuple(cells) == expected_tasks
        for row in cells.values():
            scope_ok &= (
                row["candidate_scope"] == "all checkpoint-visible global tool IDs"
                and row["visible_tools"] == EXPECTED[checkpoint][2]
            )
            finite_metrics &= all(math.isfinite(float(row[name])) for name in METRICS)
    check(
        "evaluation_matrix",
        cell_count == 10 and scope_ok and finite_metrics,
        {"cells": cell_count, "scope_ok": scope_ok, "finite": finite_metrics},
    )
    required_prompt_fields = {
        "selection_counts",
        "selection_probabilities",
        "usage_entropy_normalized",
        "gini_coefficient",
        "top_k_combination_count",
        "hottest_4_any_query_coverage",
        "hottest_4_all_query_coverage",
    }
    check(
        "prompt_diagnostics",
        all(required_prompt_fields <= set(prompt["training"][stage]) for stage in STAGES)
        and (
            routing is None
            or (routing["fixed_query_count"] > 0 and "base__task3" in routing["comparisons"])
        ),
        {
            "fixed_base_queries": None if routing is None else routing["fixed_query_count"],
            "comparisons": [] if routing is None else sorted(routing["comparisons"]),
        },
    )
    required = [
        "eval_matrix_mean_std.csv",
        "global_eval_mean_std.csv",
        "continual_metrics_mean_std.json",
        "prompt_usage.json",
        "training_time.json",
        "config.json",
        "TOOL_L2P_FAITHFUL_REPORT.md",
        "metrics_seed42.json",
        "gpu_memory_final.json",
        "completion_audit_faithful.json",
        "implementation_manifest.json",
    ]
    if routing is not None:
        required.append("prompt_routing_drift.json")
    missing = [name for name in required if not (run_dir / name).is_file()]
    with (run_dir / "eval_matrix_mean_std.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        eval_rows = list(csv.DictReader(handle))
    with (run_dir / "global_eval_mean_std.csv").open(
        "r", encoding="utf-8", newline=""
    ) as handle:
        global_rows = list(csv.DictReader(handle))
    check(
        "requested_outputs",
        not missing and len(eval_rows) == 10 and len(global_rows) == 4,
        {"missing": missing, "eval_rows": len(eval_rows), "global_rows": len(global_rows)},
    )
    report_text = (run_dir / "TOOL_L2P_FAITHFUL_REPORT.md").read_text(
        encoding="utf-8"
    )
    required_sections = [
        "从图像 L2P 到文本 Tool Retrieval",
        "Faithful 协议修正",
        "Prompt Collapse 与 Routing Drift",
        "论文 Baseline 可用性结论",
    ]
    check(
        "report_content",
        all(section in report_text for section in required_sections)
        and "**50**" in report_text,
        required_sections,
    )

    result = {
        "method": "Tool-L2P-Faithful",
        "audited_at": datetime.now().isoformat(),
        "auditor": str(Path(__file__).resolve()),
        "passed": all(row["passed"] for row in checks.values()),
        "checks": checks,
    }
    output = run_dir / "independent_completion_audit.json"
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    if not result["passed"]:
        failed = [name for name, row in checks.items() if not row["passed"]]
        raise SystemExit(f"Independent audit failed: {failed}")
    print(f"Independent audit passed: {len(checks)} checks -> {output}")


if __name__ == "__main__":
    main()
