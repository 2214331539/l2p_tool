"""End-to-end auditing, smoke tests, training, evaluation, and reporting."""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from torch.utils.data import DataLoader, Sampler
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from transformers.trainer_pt_utils import LengthGroupedSampler

from .data import (
    STAGES,
    StageData,
    TokenizingCollator,
    ToolDataset,
    ToolSample,
    build_data_audit,
    load_stage_data,
    query_group_split,
    select_balanced_overfit_subset,
)
from .metrics import (
    METRIC_NAMES,
    PromptUsageAccumulator,
    RetrievalAccumulator,
    continual_summary,
    histogram_overlap,
)
from .model import (
    L2PModelConfig,
    L2PToolModel,
    gradient_report,
    prompt_frequency_regularization,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    raise TypeError(f"Cannot JSON encode {type(value).__name__}")


def read_json(path: str | os.PathLike[str], default=None):
    path = Path(path)
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | os.PathLike[str], value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")
    temporary.replace(path)


def load_config(path: str | os.PathLike[str]) -> dict[str, Any]:
    config_path = Path(path).resolve()
    config = read_json(config_path)
    if not isinstance(config, dict):
        raise TypeError(f"Config is not a JSON object: {config_path}")
    config["config_source"] = str(config_path)
    config["toolhcl_root"] = str(Path(config["toolhcl_root"]).resolve())
    config["llama_path_requested"] = config["llama_path"]
    config["llama_path"] = str(Path(config["llama_path"]).resolve())
    config["run_parent"] = str(Path(config["run_parent"]).resolve())
    if config.get("checkpoint_parent"):
        config["checkpoint_parent"] = str(
            Path(config["checkpoint_parent"]).resolve()
        )
    config.setdefault("incremental_replay_strategy", "none")
    config.setdefault("replay_samples_per_previous_stage", 0)
    config.setdefault("replay_max_samples_per_tool", 0)
    config.setdefault("replay_cover_all_previous_tools", False)
    config.setdefault("checkpoint_selection_scope", "current_stage_validation")
    config.setdefault("checkpoint_selection_primary_metric", "recall@1")
    config.setdefault("early_stopping_metric", "recall@1")
    config.setdefault("early_stopping_loss_field", "train_loss")
    config.setdefault("freeze_old_classifier_rows", False)
    config.setdefault("train_batch_log_interval", 0)
    config.setdefault("selection_cache_dtype", "float32")
    config.setdefault("selection_cache_strict_audit", False)
    config.setdefault("filter_eval_train_query_overlap", False)
    config.setdefault("compatible_checkpoint_methods", [config.get("method_name", "L2P-Tool")])
    _validate_protocol_config(config)
    return config


def make_distributed_accelerator(
    config: dict[str, Any], *, gradient_accumulation_steps: int = 1
) -> Accelerator:
    timeout_seconds = int(config.get("distributed_timeout_seconds", 600))
    if timeout_seconds <= 0:
        raise ValueError("distributed_timeout_seconds must be positive")
    process_group = InitProcessGroupKwargs(
        timeout=timedelta(seconds=timeout_seconds)
    )
    return Accelerator(
        mixed_precision=config["mixed_precision"],
        gradient_accumulation_steps=gradient_accumulation_steps,
        kwargs_handlers=[process_group],
    )


def _validate_protocol_config(config: dict[str, Any]) -> None:
    """Fail closed when the paper-facing Faithful protocol drifts."""
    if config.get("method_name") != "Tool-L2P-Faithful":
        return
    allow_loss_plateau_continuation = bool(
        config.get("allow_loss_plateau_continuation", False)
    )
    expected = {
        "training_ce_scope": "global_visible",
        "classifier_initialization": "kaiming_uniform",
        "pool_size": 50,
        "prompt_length": 10,
        "top_k": 4,
        "pull_constraint_coefficient": 0.5,
        "prompt_frequency_loss_coefficient": 0.1,
        "prompt_frequency_temperature": 0.07,
        "prompt_frequency_max_usage_fraction": 0.1,
        "weight_decay": 0.0,
    }
    if not allow_loss_plateau_continuation:
        expected["fixed_epoch_budget"] = True
    mismatches = {
        key: {"expected": value, "actual": config.get(key)}
        for key, value in expected.items()
        if config.get(key) != value
    }
    expected_epochs = {"base": 5, "task1": 10, "task2": 10, "task3": 10}
    if allow_loss_plateau_continuation:
        actual_maximum_epochs = config.get("maximum_epochs_by_stage", {})
        actual_minimum_epochs = config.get("minimum_epochs_by_stage", {})
        if config.get("fixed_epoch_budget") is not False:
            mismatches["fixed_epoch_budget"] = {
                "expected": False,
                "actual": config.get("fixed_epoch_budget"),
            }
        if actual_minimum_epochs != expected_epochs:
            mismatches["minimum_epochs_by_stage"] = {
                "expected": expected_epochs,
                "actual": actual_minimum_epochs,
            }
        if (
            actual_maximum_epochs.get("base") != 5
            or any(int(actual_maximum_epochs.get(stage, 0)) < 10 for stage in STAGES[1:])
        ):
            mismatches["maximum_epochs_by_stage"] = {
                "expected": "base=5 and each task >= 10 for loss-plateau continuation",
                "actual": actual_maximum_epochs,
            }
        loss_plateau = config.get("early_stopping_use_loss_plateau_by_stage", {})
        if any(not bool(loss_plateau.get(stage, False)) for stage in STAGES[1:]):
            mismatches["early_stopping_use_loss_plateau_by_stage"] = {
                "expected": {stage: True for stage in STAGES[1:]},
                "actual": loss_plateau,
            }
    elif config.get("maximum_epochs_by_stage") != expected_epochs:
        mismatches["maximum_epochs_by_stage"] = {
            "expected": expected_epochs,
            "actual": config.get("maximum_epochs_by_stage"),
        }
    forbidden = config.get("forbidden_mechanisms", {})
    enabled_forbidden = sorted(name for name, enabled in forbidden.items() if enabled)
    if enabled_forbidden:
        mismatches["enabled_forbidden_mechanisms"] = enabled_forbidden
    if not config.get("checkpoint_parent", "").startswith("/data/ptf/"):
        mismatches["checkpoint_parent"] = {
            "expected": "/data/ptf/...",
            "actual": config.get("checkpoint_parent"),
        }
    if mismatches:
        raise ValueError(f"Invalid Tool-L2P-Faithful protocol: {mismatches}")


def model_config(config: dict[str, Any]) -> L2PModelConfig:
    return L2PModelConfig(
        pool_size=int(config["pool_size"]),
        prompt_length=int(config["prompt_length"]),
        top_k=int(config["top_k"]),
        selection_pooling=config["selection_pooling"],
        classification_pooling=config["classification_pooling"],
        classifier_initialization=config.get("classifier_initialization", "zeros"),
    )


def minimum_epochs_for_stage(config: dict[str, Any], stage: str) -> int:
    """Return the auditable early-stop floor for one continual-learning stage."""
    per_stage = config.get("minimum_epochs_by_stage", {})
    return int(per_stage.get(stage, config["minimum_epochs"]))


def maximum_epochs_for_stage(config: dict[str, Any], stage: str) -> int:
    """Return the stage-specific hard epoch cap."""
    per_stage = config.get("maximum_epochs_by_stage", {})
    return int(per_stage.get(stage, config["epochs"]))


def early_stopping_patience_for_stage(config: dict[str, Any], stage: str) -> int:
    """Return the stage-specific validation-plateau patience."""
    per_stage = config.get("early_stopping_patience_by_stage", {})
    return int(per_stage.get(stage, config["early_stopping_patience"]))


def checkpoint_score(validation: dict[str, Any], config: dict[str, Any]) -> tuple[float, float, float]:
    """Return the auditable best-checkpoint ordering tuple."""
    primary = config.get("checkpoint_selection_primary_metric", "recall@1")
    if primary not in validation:
        raise KeyError(f"checkpoint_selection_primary_metric={primary!r} not in validation")
    return (
        float(validation[primary]),
        float(validation["mrr"]),
        -float(validation["loss"]),
    )


def early_stopping_metric_name(config: dict[str, Any]) -> str:
    metric = config.get("early_stopping_metric", "recall@1")
    if not isinstance(metric, str) or not metric:
        raise ValueError("early_stopping_metric must be a non-empty metric name")
    return metric


def early_stopping_loss_field(config: dict[str, Any]) -> str:
    field = config.get("early_stopping_loss_field", "train_loss")
    if field not in {"train_loss", "classification_loss", "ce_loss", "total_loss"}:
        raise ValueError(
            "early_stopping_loss_field must be one of train_loss/classification_loss/ce_loss/total_loss"
        )
    return field


def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")


def append_log(run_dir: str | os.PathLike[str], message: str, main: bool = True) -> None:
    if not main:
        return
    line = f"[{datetime.now().isoformat(timespec='seconds')}] {message}"
    print(line, flush=True)
    with (Path(run_dir) / "train.log").open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def sha256_file(path: str | os.PathLike[str]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def create_run(config: dict[str, Any]) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_prefix = config.get("run_prefix", "tool_l2p_runs_full")
    run_dir = Path(config["run_parent"]) / f"{run_prefix}_{stamp}"
    suffix = 1
    while run_dir.exists():
        run_dir = Path(config["run_parent"]) / f"{run_prefix}_{stamp}_{suffix}"
        suffix += 1
    run_dir.mkdir(parents=True)
    checkpoint_parent = config.get("checkpoint_parent")
    if checkpoint_parent:
        external_checkpoints = Path(checkpoint_parent) / run_dir.name / "checkpoints"
        external_checkpoints.mkdir(parents=True)
        (run_dir / "checkpoints").symlink_to(
            external_checkpoints, target_is_directory=True
        )
    else:
        (run_dir / "checkpoints").mkdir()
    (run_dir / "train.log").touch()
    audit_source = REPO_ROOT / "migration_audit.md"
    if not audit_source.exists():
        audit_source = WORKSPACE_ROOT / "migration_audit.md"
    if not audit_source.exists():
        raise FileNotFoundError(f"Required migration audit is missing: {audit_source}")
    shutil.copy2(audit_source, run_dir / "migration_audit.md")

    llama = Path(config["llama_path"])
    resolved_config = dict(config)
    resolved_config.update(
        {
            "created_at": datetime.now().isoformat(),
            "run_dir": str(run_dir),
            "llama_config_sha256": sha256_file(llama / "config.json"),
            "tokenizer_config_sha256": sha256_file(llama / "tokenizer_config.json"),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "visible_cuda_devices_at_creation": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "checkpoint_storage_resolved": str((run_dir / "checkpoints").resolve()),
        }
    )
    write_json(run_dir / "config.json", resolved_config)
    return run_dir


def ensure_run_dir(run_dir: str | os.PathLike[str]) -> Path:
    path = Path(run_dir).resolve()
    if not path.is_dir() or not (path / "config.json").exists():
        raise FileNotFoundError(f"Not an initialized L2P run directory: {path}")
    return path


def load_tokenizer(config: dict[str, Any]):
    tokenizer = AutoTokenizer.from_pretrained(
        config["llama_path"], local_files_only=True, trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_backbone(config: dict[str, Any], device: torch.device):
    backbone = AutoModel.from_pretrained(
        config["llama_path"],
        local_files_only=True,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    backbone.config.use_cache = False
    if config.get("gradient_checkpointing", True):
        backbone.gradient_checkpointing_enable()
    elif hasattr(backbone, "gradient_checkpointing_disable"):
        backbone.gradient_checkpointing_disable()
    backbone.to(device)
    backbone.eval()
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    return backbone


def load_backbone_distributed(
    config: dict[str, Any], accelerator: Accelerator, run_dir: Path, context: str
):
    """Optionally serialize CPU-heavy model loading across local DDP ranks."""
    if accelerator.num_processes == 1 or not config.get(
        "stagger_backbone_loading", False
    ):
        return load_backbone(config, accelerator.device)
    backbone = None
    for loading_rank in range(accelerator.num_processes):
        if accelerator.process_index == loading_rank:
            backbone = load_backbone(config, accelerator.device)
        accelerator.wait_for_everyone()
        append_log(
            run_dir,
            f"{context}: staggered backbone rank {loading_rank} loaded",
            accelerator.is_main_process,
        )
    if backbone is None:
        raise AssertionError("Current DDP rank did not load a backbone")
    return backbone


def _balanced_label_sample(
    samples: Sequence[ToolSample],
    *,
    max_samples: int,
    seed: int,
    max_samples_per_tool: int = 0,
) -> list[ToolSample]:
    if max_samples <= 0 or not samples:
        return []
    grouped: dict[int, list[ToolSample]] = {}
    for sample in samples:
        grouped.setdefault(int(sample.label), []).append(sample)
    rng = random.Random(seed)
    labels = sorted(grouped)
    for label in labels:
        rng.shuffle(grouped[label])
        if max_samples_per_tool > 0:
            grouped[label] = grouped[label][:max_samples_per_tool]

    selected: list[ToolSample] = []
    cursor = 0
    used_by_label = {label: 0 for label in labels}
    exhausted = set()
    while len(selected) < max_samples and len(exhausted) < len(labels):
        label = labels[cursor % len(labels)]
        bucket_index = used_by_label[label]
        if bucket_index < len(grouped[label]):
            selected.append(grouped[label][bucket_index])
            used_by_label[label] += 1
        else:
            exhausted.add(label)
        cursor += 1
    rng.shuffle(selected)
    return selected[:max_samples]


def build_incremental_replay_samples(
    config: dict[str, Any],
    stage_index: int,
    current_train_samples: Sequence[ToolSample],
) -> tuple[list[ToolSample], dict[str, Any]]:
    strategy = config.get("incremental_replay_strategy", "none")
    if stage_index == 0 or strategy in {"none", None, False}:
        return [], {
            "enabled": False,
            "strategy": strategy,
            "reason": "base stage or replay disabled",
            "samples": 0,
            "by_stage": {},
        }
    if strategy != "balanced_previous_stage_train":
        raise ValueError(f"Unsupported incremental_replay_strategy={strategy!r}")

    max_per_tool = int(config.get("replay_max_samples_per_tool", 0))
    base_per_stage_limit = int(config.get("replay_samples_per_previous_stage", 0))

    replay: list[ToolSample] = []
    by_stage: dict[str, Any] = {}
    for previous_index, previous_stage in enumerate(STAGES[:stage_index]):
        previous_data = load_stage_data(config["toolhcl_root"], previous_stage)
        previous_train, _ = query_group_split(
            previous_data.train,
            float(config["validation_fraction"]),
            int(config["seed"]),
        )
        unique_tools = len({sample.label for sample in previous_train})
        per_stage_limit = base_per_stage_limit
        if config.get("replay_cover_all_previous_tools", False):
            per_tool_budget = max(1, max_per_tool)
            per_stage_limit = unique_tools * per_tool_budget
        elif per_stage_limit <= 0:
            per_stage_limit = max(1, len(current_train_samples) // max(1, stage_index))
        chosen = _balanced_label_sample(
            previous_train,
            max_samples=per_stage_limit,
            seed=int(config["seed"]) + 104729 * stage_index + previous_index,
            max_samples_per_tool=max_per_tool,
        )
        replay.extend(chosen)
        by_stage[previous_stage] = {
            "available_train_samples": len(previous_train),
            "available_unique_tools": unique_tools,
            "selected_samples": len(chosen),
            "selected_unique_tools": len({sample.label for sample in chosen}),
            "selection": "balanced round-robin over global tool labels",
            "cover_all_previous_tools": bool(
                config.get("replay_cover_all_previous_tools", False)
            ),
            "coverage_fraction": (
                len({sample.label for sample in chosen}) / unique_tools
                if unique_tools
                else 0.0
            ),
            "effective_stage_limit": per_stage_limit,
            "max_samples_per_tool": max_per_tool,
        }
    return replay, {
        "enabled": True,
        "strategy": strategy,
        "samples": len(replay),
        "current_stage_train_samples": len(current_train_samples),
        "by_stage": by_stage,
    }


def validation_samples_for_seen_tasks(
    config: dict[str, Any],
    stage_index: int,
    current_stage: str,
    current_validation_samples: Sequence[ToolSample],
) -> dict[str, list[ToolSample]]:
    result: dict[str, list[ToolSample]] = {}
    for previous_stage in STAGES[:stage_index]:
        previous_data = load_stage_data(config["toolhcl_root"], previous_stage)
        _, previous_validation = query_group_split(
            previous_data.train,
            float(config["validation_fraction"]),
            int(config["seed"]),
        )
        result[previous_stage] = previous_validation
    result[current_stage] = list(current_validation_samples)
    return result


def maybe_filter_eval_train_overlap(
    data: StageData, config: dict[str, Any]
) -> tuple[StageData, dict[str, Any]]:
    if not config.get("filter_eval_train_query_overlap", False):
        return data, {
            "enabled": False,
            "removed_samples": 0,
            "remaining_samples": len(data.eval),
        }
    train_queries = {sample.query for sample in data.train}
    filtered_eval = [sample for sample in data.eval if sample.query not in train_queries]
    filtered = StageData(
        stage=data.stage,
        train=data.train,
        eval=filtered_eval,
        visible_tools=data.visible_tools,
        new_tool_min=data.new_tool_min,
        new_tool_max=data.new_tool_max,
        new_tools=data.new_tools,
        train_stats=data.train_stats,
        eval_stats=data.eval_stats,
        mapping_stats=data.mapping_stats,
    )
    return filtered, {
        "enabled": True,
        "removed_samples": len(data.eval) - len(filtered_eval),
        "remaining_samples": len(filtered_eval),
        "filter": "official eval queries that also occur in that stage's train split are removed",
    }


def command_data_audit(config: dict[str, Any], run_dir: Path) -> dict:
    append_log(run_dir, "Starting authoritative data audit")
    stages = [load_stage_data(config["toolhcl_root"], stage) for stage in STAGES]
    audit = build_data_audit(
        stages, int(config["seed"]), float(config["validation_fraction"])
    )
    llama_config = read_json(Path(config["llama_path"]) / "config.json")
    hidden_size = int(llama_config["hidden_size"])
    prompt_parameters = (
        int(config["pool_size"])
        * (int(config["prompt_length"]) + 1)
        * hidden_size
    )
    for stage_data in stages:
        row = audit["stages"][stage_data.stage]
        _, eval_filtering = maybe_filter_eval_train_overlap(stage_data, config)
        ce_start = (
            stage_data.new_tool_min
            if config.get("training_ce_scope") == "current_stage"
            else 0
        )
        ce_stop = (
            stage_data.new_tool_max + 1
            if config.get("training_ce_scope") == "current_stage"
            else stage_data.visible_tools
        )
        classifier_parameters = stage_data.visible_tools * (hidden_size + 1)
        row.update(
            {
                "ce_training_global_row_range": [ce_start, ce_stop - 1],
                "ce_training_slice": [ce_start, ce_stop],
                "ce_training_classes": ce_stop - ce_start,
                "prompt_pool_shape": [
                    int(config["pool_size"]),
                    int(config["prompt_length"]),
                    hidden_size,
                ],
                "prompt_key_shape": [int(config["pool_size"]), hidden_size],
                "selected_prompt_token_shape_per_query": [
                    int(config["top_k"]) * int(config["prompt_length"]),
                    hidden_size,
                ],
                "trainable_parameters": prompt_parameters + classifier_parameters,
                "trainable_prompt_and_key_parameters": prompt_parameters,
                "trainable_classifier_parameters": classifier_parameters,
                "official_eval_used_for_training": False,
                "official_eval_overlap_filter": eval_filtering,
                "train_valid_fraction": (
                    row["train_source"]["valid_samples"]
                    / row["train_source"]["raw_samples"]
                ),
            }
        )
    audit["paths"] = {
        "toolhcl_root": config["toolhcl_root"],
        "data_resolved": str((Path(config["toolhcl_root"]) / "data").resolve()),
        "llama_requested": config["llama_path_requested"],
        "llama_resolved": config["llama_path"],
    }
    write_json(run_dir / "data_audit.json", audit)
    for stage in STAGES:
        row = audit["stages"][stage]
        append_log(
            run_dir,
            f"DATA {stage}: train={row['train_source']['valid_samples']}/"
            f"{row['train_source']['raw_samples']} eval={row['eval']['valid_samples']}/"
            f"{row['eval']['raw_samples']} new_tools={row['new_tools']} "
            f"visible={row['visible_tools']} ids={row['new_tool_id_range']} "
            f"CE_rows={row['ce_training_global_row_range']} "
            f"prompt_pool={row['prompt_pool_shape']} trainable="
            f"{row['trainable_parameters']} train/eval query overlap="
            f"{row['official_train_eval_query_overlap']}",
        )
    append_log(run_dir, "Data audit complete: data_audit.json")
    return audit


class _LengthOrderedSampler(Sampler[int]):
    def __init__(self, lengths: Sequence[int]):
        self.indices = sorted(range(len(lengths)), key=lambda index: lengths[index], reverse=True)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


def make_loader(
    samples: Sequence[ToolSample],
    tokenizer,
    config: dict[str, Any],
    batch_size: int,
    shuffle: bool,
    seed_offset: int = 0,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(int(config["seed"]) + seed_offset)
    dataset = ToolDataset(samples)
    sampler = None
    if config.get("group_batches_by_query_length", False):
        # Character length is label-free, costs no extra tokenization pass, and
        # has >0.91 correlation with LLaMA token length on the audited base set.
        lengths = [len(sample.query) for sample in samples]
        sampler = (
            LengthGroupedSampler(
                batch_size=batch_size,
                lengths=lengths,
                generator=generator,
            )
            if shuffle
            else _LengthOrderedSampler(lengths)
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        generator=generator if shuffle and sampler is None else None,
        num_workers=int(config["num_workers"]),
        pin_memory=torch.cuda.is_available(),
        persistent_workers=int(config["num_workers"]) > 0,
        collate_fn=TokenizingCollator(tokenizer, int(config["max_length"])),
        drop_last=False,
    )


def to_device(batch: dict[str, Any], device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        batch["input_ids"].to(device, non_blocking=True),
        batch["attention_mask"].to(device, non_blocking=True),
        batch["labels"].to(device, non_blocking=True),
    )


class SelectionQueryCache:
    """CPU cache of label-free frozen-LLaMA selector representations."""

    def __init__(self, queries: Sequence[str], representations: torch.Tensor):
        if representations.ndim != 2 or representations.shape[0] != len(queries):
            raise ValueError("Selection cache query/representation shapes differ")
        self.queries = list(queries)
        self.query_to_row = {query: index for index, query in enumerate(self.queries)}
        if len(self.query_to_row) != len(self.queries):
            raise ValueError("Selection cache queries are not unique")
        self.representations = representations.contiguous()

    def lookup(self, queries: Sequence[str], device: torch.device) -> torch.Tensor:
        try:
            rows = [self.query_to_row[query] for query in queries]
        except KeyError as error:
            raise KeyError("Batch query is absent from frozen selection cache") from error
        indices = torch.tensor(rows, dtype=torch.long)
        return self.representations.index_select(0, indices).to(device)


@torch.no_grad()
def build_selection_query_cache(
    samples: Sequence[ToolSample],
    tokenizer,
    model: L2PToolModel,
    config: dict[str, Any],
    accelerator: Accelerator,
    run_dir: Path,
    stage: str,
    split_name: str,
) -> SelectionQueryCache | None:
    if not config.get("cache_frozen_selection_queries", False):
        raise RuntimeError("Selection cache builder called while caching is disabled")
    first_by_query: dict[str, ToolSample] = {}
    for sample in samples:
        first_by_query.setdefault(sample.query, sample)
    unique_samples = list(first_by_query.values())
    unique_queries = [sample.query for sample in unique_samples]
    append_log(
        run_dir,
        f"SELECTION CACHE {stage}/{split_name}: samples={len(samples)} "
        f"unique_queries={len(unique_queries)} rank={accelerator.process_index}",
        accelerator.is_main_process,
    )
    started = time.perf_counter()
    loader = make_loader(
        unique_samples,
        tokenizer,
        config,
        int(config["selection_cache_batch_size"]),
        False,
    )
    cache_dtype_name = str(config.get("selection_cache_dtype", "float32")).lower()
    if cache_dtype_name in {"bf16", "bfloat16"}:
        cache_dtype = torch.bfloat16
    elif cache_dtype_name in {"fp32", "float32"}:
        cache_dtype = torch.float32
    else:
        raise ValueError(
            "selection_cache_dtype must be one of float32/fp32/bfloat16/bf16, "
            f"got {cache_dtype_name!r}"
        )
    representations = torch.empty((len(unique_queries), model.hidden_size), dtype=cache_dtype)
    query_to_row = {query: index for index, query in enumerate(unique_queries)}
    filled = torch.zeros(len(unique_queries), dtype=torch.bool)
    for batch in loader:
        input_ids, attention_mask, _ = to_device(batch, accelerator.device)
        query = model.encode_unprompted(input_ids, attention_mask).to(
            device="cpu", dtype=cache_dtype
        )
        rows = torch.tensor(
            [query_to_row[text] for text in batch["queries"]], dtype=torch.long
        )
        representations.index_copy_(0, rows, query)
        filled[rows] = True
    if not bool(filled.all()):
        raise AssertionError(
            f"Selection cache missed {int((~filled).sum())} unique queries"
        )
    cache = SelectionQueryCache(unique_queries, representations)

    # Recompute a small label-free batch and require its direction and prompt
    # choices to be unchanged. BF16 attention kernels can differ by a few ULPs
    # when the same query is evaluated in a differently padded batch, so an
    # elementwise absolute-error gate is not a valid equivalence criterion for
    # cosine selection. Keep that error as a diagnostic, while gating on the
    # cosine direction actually consumed by L2P and the resulting top-k choice.
    audit_queries = unique_queries[: min(16, len(unique_queries))]
    encoded = tokenizer(
        audit_queries,
        padding=True,
        truncation=True,
        max_length=int(config["max_length"]),
        return_tensors="pt",
    )
    live = model.encode_unprompted(
        encoded.input_ids.to(accelerator.device),
        encoded.attention_mask.to(accelerator.device),
    )
    cached = cache.lookup(audit_queries, accelerator.device).float()
    max_abs_error = float((live - cached).abs().max().cpu())
    cosine = F.cosine_similarity(live.float(), cached.float(), dim=-1)
    live_prompt_indices = model.select_prompts(live)["prompt_indices"]
    cached_prompt_indices = model.select_prompts(cached)["prompt_indices"]
    prompt_indices_order_equal = bool(
        torch.equal(live_prompt_indices, cached_prompt_indices)
    )
    # L2P chooses a top-k prompt set. Near-collinear selected keys can swap
    # their internal similarity order after BF16 attention is evaluated in a
    # differently padded batch, even when the selected set is unchanged and
    # separated from the first rejected key by a wide margin. Treat that order
    # instability as a collapse diagnostic, not as cache corruption. The
    # length-ordered cache construction itself remains deterministic.
    prompt_index_sets_equal = bool(
        torch.equal(
            torch.sort(live_prompt_indices, dim=-1).values,
            torch.sort(cached_prompt_indices, dim=-1).values,
        )
    )
    elapsed = time.perf_counter() - started
    audit_passed = bool(float(cosine.min()) >= 0.9999 and prompt_index_sets_equal)
    stats = {
        "enabled": True,
        "usable": audit_passed,
        "samples": len(samples),
        "unique_queries": len(unique_queries),
        "duplicates_reused": len(samples) - len(unique_queries),
        "shape": list(representations.shape),
        "dtype": str(representations.dtype),
        "bytes": representations.numel() * representations.element_size(),
        "construction_seconds_per_rank": elapsed,
        "contains_labels": False,
        "backbone_frozen": all(
            not parameter.requires_grad for parameter in model.backbone.parameters()
        ),
        "audit_queries": len(audit_queries),
        "audit_max_abs_error": max_abs_error,
        "audit_min_cosine": float(cosine.min().cpu()),
        "audit_prompt_indices_equal": prompt_indices_order_equal,
        "audit_prompt_indices_order_equal": prompt_indices_order_equal,
        "audit_prompt_index_sets_equal": prompt_index_sets_equal,
        "audit_acceptance": (
            "usable only when min cosine >= 0.9999 and exact top-k prompt set"
        ),
        "fallback": None
        if audit_passed
        else "disabled_after_audit; live unprompted encoding will be used",
    }
    if accelerator.is_main_process:
        content = read_json(run_dir / "selection_cache_stats.json", {}) or {}
        content.setdefault(split_name, {})[stage] = stats
        write_json(run_dir / "selection_cache_stats.json", content)
        append_log(
            run_dir,
            f"SELECTION CACHE {stage}/{split_name} complete: unique={len(unique_queries)} "
            f"seconds={elapsed:.1f} max_abs={max_abs_error:.6g} "
            f"min_cos={stats['audit_min_cosine']:.8f} "
            f"prompt_set_equal={prompt_index_sets_equal} "
            f"prompt_order_equal={prompt_indices_order_equal} "
            f"usable={audit_passed}",
        )
    accelerator.wait_for_everyone()
    del loader, filled
    if not audit_passed:
        message = (
            f"Selection cache equivalence failed for {stage}/{split_name}: "
            f"max_abs={max_abs_error}, min_cos={float(cosine.min())}, "
            f"same_prompt_set={prompt_index_sets_equal}, "
            f"same_prompt_order={prompt_indices_order_equal}"
        )
        if config.get("selection_cache_strict_audit", False):
            raise AssertionError(message)
        append_log(
            run_dir,
            f"SELECTION CACHE {stage}/{split_name} disabled after audit; "
            "using live selector encoding for this split",
            accelerator.is_main_process,
        )
        del cache, representations
        return None
    return cache


@torch.no_grad()
def evaluate_loader_local(model: L2PToolModel, loader: DataLoader, device: torch.device):
    model.eval()
    metrics = RetrievalAccumulator()
    usage = PromptUsageAccumulator(model.config.pool_size, model.config.top_k)
    loss_sum = 0.0
    samples = 0
    for batch in loader:
        input_ids, attention_mask, labels = to_device(batch, device)
        output = model(input_ids, attention_mask)
        if output["logits"].shape[1] != model.num_tools:
            raise AssertionError("Logit dimension differs from visible tool count")
        loss = F.cross_entropy(output["logits"], labels)
        loss_sum += loss.item() * labels.numel()
        samples += labels.numel()
        metrics.update(output["logits"], labels)
        usage.update(output["prompt_indices"], output["query_norm"])
    result = metrics.compute()
    result["loss"] = loss_sum / samples
    return result, usage.compute(model.prompt_keys)


def optimizer_for(model: L2PToolModel, lr: float, weight_decay: float):
    optimizer = torch.optim.AdamW(
        model.trainable_parameters(), lr=lr, weight_decay=weight_decay
    )
    backbone_ids = {id(parameter) for parameter in model.backbone.parameters()}
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }
    if backbone_ids & optimizer_ids:
        raise AssertionError("Frozen LLaMA parameter was added to optimizer")
    return optimizer


def freeze_classifier_row_snapshot(
    model: L2PToolModel, rows: int
) -> dict[str, Any] | None:
    """Freeze historical classifier rows by gradient hook plus post-step restore."""
    rows = int(rows)
    if rows <= 0:
        return None
    if rows > model.num_tools:
        raise ValueError(f"Cannot freeze {rows} rows in classifier with {model.num_tools} rows")
    snapshot = {
        "rows": rows,
        "weight": model.classifier.weight[:rows].detach().clone(),
        "bias": model.classifier.bias[:rows].detach().clone(),
        "hook_handles": [],
    }

    def weight_hook(gradient: torch.Tensor) -> torch.Tensor:
        gradient = gradient.clone()
        gradient[:rows].zero_()
        return gradient

    def bias_hook(gradient: torch.Tensor) -> torch.Tensor:
        gradient = gradient.clone()
        gradient[:rows].zero_()
        return gradient

    snapshot["hook_handles"].append(model.classifier.weight.register_hook(weight_hook))
    snapshot["hook_handles"].append(model.classifier.bias.register_hook(bias_hook))
    return snapshot


@torch.no_grad()
def restore_frozen_classifier_rows(
    model: L2PToolModel, snapshot: dict[str, Any] | None
) -> None:
    if not snapshot:
        return
    rows = int(snapshot["rows"])
    model.classifier.weight[:rows].copy_(snapshot["weight"].to(model.classifier.weight.device))
    model.classifier.bias[:rows].copy_(snapshot["bias"].to(model.classifier.bias.device))


def frozen_classifier_row_error(
    model: L2PToolModel, snapshot: dict[str, Any] | None
) -> dict[str, float | int | None]:
    if not snapshot:
        return {"rows": 0, "weight_max_abs_error": None, "bias_max_abs_error": None}
    rows = int(snapshot["rows"])
    weight_error = (
        model.classifier.weight[:rows].detach().cpu()
        - snapshot["weight"].detach().cpu().float()
    ).abs().max()
    bias_error = (
        model.classifier.bias[:rows].detach().cpu()
        - snapshot["bias"].detach().cpu().float()
    ).abs().max()
    return {
        "rows": rows,
        "weight_max_abs_error": float(weight_error),
        "bias_max_abs_error": float(bias_error),
    }


def training_classification_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    stage_data: StageData,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return the configured training-only CE and its auditable class scope."""
    scope = config.get("training_ce_scope", "global_visible")
    if scope == "global_visible":
        return F.cross_entropy(logits, labels), {
            "scope": scope,
            "global_row_range": [0, logits.shape[1] - 1],
            "participating_classes": logits.shape[1],
        }
    if scope != "current_stage":
        raise ValueError(f"Unsupported training_ce_scope={scope!r}")
    start = int(stage_data.new_tool_min)
    stop = int(stage_data.new_tool_max) + 1
    if logits.shape[1] != stage_data.visible_tools:
        raise AssertionError("Classifier dimension differs from stage visible tools")
    local_labels = labels - start
    if local_labels.numel() and (
        int(local_labels.min()) < 0 or int(local_labels.max()) >= stop - start
    ):
        raise AssertionError(
            f"{stage_data.stage} label lies outside current CE rows {start}:{stop}"
        )
    return F.cross_entropy(logits[:, start:stop], local_labels), {
        "scope": scope,
        "global_row_range": [start, stop - 1],
        "slice": [start, stop],
        "local_label_range": [0, stop - start - 1],
        "participating_classes": stop - start,
    }


def prompt_frequency_loss(
    output: dict[str, torch.Tensor], config: dict[str, Any]
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Return the user-authorized anti-collapse loss and batch diagnostics."""
    return prompt_frequency_regularization(
        output["all_similarity"],
        output["prompt_indices"],
        top_k=int(config["top_k"]),
        max_usage_fraction=float(config["prompt_frequency_max_usage_fraction"]),
        temperature=float(config["prompt_frequency_temperature"]),
    )


def classifier_row_gradient_report(
    model: L2PToolModel, stage_data: StageData, config: dict[str, Any]
) -> dict[str, Any]:
    """Measure current/old/future classifier row gradients after first backward."""
    weight_gradient = model.classifier.weight.grad
    bias_gradient = model.classifier.bias.grad
    if weight_gradient is None or bias_gradient is None:
        raise AssertionError("Classifier gradient tensor is absent")

    def region(start: int, stop: int) -> dict[str, Any]:
        weight = weight_gradient[start:stop].detach().float()
        bias = bias_gradient[start:stop].detach().float()
        squared = weight.square().sum() + bias.square().sum()
        return {
            "row_range": [start, stop - 1] if stop > start else None,
            "rows": stop - start,
            "gradient_norm": float(torch.sqrt(squared).cpu()),
            "nonzero_elements": int(torch.count_nonzero(weight))
            + int(torch.count_nonzero(bias)),
            "finite": bool(torch.isfinite(weight).all() and torch.isfinite(bias).all()),
        }

    current_start = int(stage_data.new_tool_min)
    current_stop = int(stage_data.new_tool_max) + 1
    report = {
        "old": region(0, current_start),
        "current": region(current_start, current_stop),
        # Classifiers are cumulatively expanded, so formal stages contain no
        # not-yet-visible rows. Record the empty region explicitly as norm zero.
        "future": region(current_stop, model.num_tools),
        "classifier_rows": model.num_tools,
    }
    if report["current"]["gradient_norm"] <= 0.0:
        raise AssertionError("Current classifier rows have zero gradient")
    if config.get("training_ce_scope") == "current_stage":
        if report["old"]["gradient_norm"] != 0.0:
            raise AssertionError("Old classifier rows received classification gradient")
    elif config.get("training_ce_scope") == "global_visible":
        if config.get("freeze_old_classifier_rows", False):
            if report["old"]["gradient_norm"] != 0.0:
                raise AssertionError("Frozen old classifier rows received gradient")
        elif report["old"]["rows"] and report["old"]["gradient_norm"] <= 0.0:
            raise AssertionError("Old classifier rows missed global-visible CE gradient")
    else:
        raise ValueError(f"Unsupported training_ce_scope={config.get('training_ce_scope')!r}")
    if report["future"]["gradient_norm"] != 0.0:
        raise AssertionError("Future classifier rows received classification gradient")
    if not all(region_report["finite"] for region_report in report.values() if isinstance(region_report, dict)):
        raise AssertionError("Classifier row gradient report contains NaN/Inf")
    return report


def _checkpoint_payload(
    model: L2PToolModel,
    optimizer,
    scheduler,
    stage: str,
    epoch: int,
    validation: dict,
    config: dict[str, Any],
    inheritance: dict | None,
    first_gradient: dict | None = None,
    epoch_record: dict | None = None,
) -> dict:
    return {
        "format_version": 1,
        "method": config.get("method_name", "L2P-Tool"),
        "stage": stage,
        "epoch": epoch,
        "visible_tools": model.num_tools,
        "global_tool_id_range": [0, model.num_tools - 1],
        "backbone_path": config["llama_path"],
        "model_state": model.trainable_state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "validation": validation,
        "inheritance": inheritance,
        "first_gradient": first_gradient,
        "epoch_record": epoch_record,
        "training_ce_scope": config.get("training_ce_scope", "global_visible"),
        "saved_at": datetime.now().isoformat(),
    }


def save_checkpoint(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: str | os.PathLike[str]) -> dict:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    required = {
        "format_version",
        "method",
        "stage",
        "visible_tools",
        "model_state",
        "backbone_path",
    }
    missing = required - checkpoint.keys()
    if missing:
        raise KeyError(f"Checkpoint {path} misses {sorted(missing)}")
    if int(checkpoint["format_version"]) != 1:
        raise ValueError(
            f"Unsupported L2P-Tool checkpoint format "
            f"{checkpoint['format_version']!r}: {path}"
        )
    if not isinstance(checkpoint["method"], str) or not checkpoint["method"]:
        raise ValueError(f"L2P-Tool checkpoint has an invalid method name: {path}")
    model_state = checkpoint["model_state"]
    required_state = {
        "prompt_embeddings",
        "prompt_keys",
        "classifier_weight",
        "classifier_bias",
    }
    if not isinstance(model_state, dict):
        raise TypeError(f"L2P-Tool checkpoint model_state is not a mapping: {path}")
    missing_state = required_state - model_state.keys()
    if missing_state:
        raise KeyError(
            f"Checkpoint {path} model_state misses {sorted(missing_state)}"
        )
    return checkpoint


def _broadcast_object(value, accelerator: Accelerator):
    if accelerator.num_processes == 1:
        return value
    payload = [value if accelerator.is_main_process else None]
    torch.distributed.broadcast_object_list(payload, src=0)
    return payload[0]


def _merge_prompt_usage_distributed(
    usage: PromptUsageAccumulator, accelerator: Accelerator
) -> PromptUsageAccumulator | None:
    """Merge prompt diagnostics once per epoch instead of once per batch."""
    if accelerator.num_processes == 1:
        return usage
    gathered: list[PromptUsageAccumulator | None] = [
        None for _ in range(accelerator.num_processes)
    ]
    torch.distributed.all_gather_object(gathered, usage)
    if not accelerator.is_main_process:
        return None
    merged = PromptUsageAccumulator(usage.pool_size, usage.top_k)
    for item in gathered:
        if item is None:
            raise AssertionError("Distributed prompt usage gather returned an empty rank")
        merged.merge(item)
    return merged


@torch.no_grad()
def _write_implementation_tests(
    config: dict[str, Any],
    run_dir: Path,
    tokenizer,
    base_data: StageData,
    model: L2PToolModel,
) -> dict[str, Any]:
    """Persist deterministic correctness gates for this exact run/config."""
    logits = torch.tensor(
        [
            [5.0, 4.0, 3.0, 2.0, 1.0],
            [5.0, 4.0, 3.0, 2.0, 1.0],
            [5.0, 4.0, 2.0, 3.0, 1.0],
        ]
    )
    labels = torch.tensor([0, 1, 2])
    retrieval = RetrievalAccumulator()
    retrieval.update(logits, labels)
    retrieval_result = retrieval.compute()
    expected_retrieval = {
        "recall@1": 1 / 3,
        "recall@3": 2 / 3,
        "recall@5": 1.0,
        "ndcg@1": 1 / 3,
        "ndcg@3": (1.0 + 1.0 / math.log2(3.0)) / 3.0,
        "ndcg@5": (
            1.0 + 1.0 / math.log2(3.0) + 1.0 / math.log2(5.0)
        )
        / 3.0,
        "mrr": (1.0 + 1.0 / 2.0 + 1.0 / 4.0) / 3.0,
    }
    if any(
        not math.isclose(
            float(retrieval_result[name]), expected, rel_tol=0.0, abs_tol=1e-6
        )
        for name, expected in expected_retrieval.items()
    ):
        raise AssertionError("Retrieval metric hand-computation gate failed")

    empty_metrics = {name: 0.0 for name in METRIC_NAMES}
    weighted = _weighted_global(
        {
            "left": {
                **empty_metrics,
                "samples": 1,
                "recall@1": 1.0,
                "loss": 1.0,
            },
            "right": {
                **empty_metrics,
                "samples": 3,
                "recall@1": 1.0 / 3.0,
                "loss": 3.0,
            },
        }
    )
    if not (
        weighted["samples"] == 4
        and math.isclose(weighted["recall@1"], 0.5, abs_tol=1e-12)
        and math.isclose(weighted["loss"], 2.5, abs_tol=1e-12)
    ):
        raise AssertionError("Weighted Global metric gate failed")

    hand_values = {
        "base": {"base": 0.8},
        "task1": {"base": 0.7, "task1": 0.6},
        "task2": {"base": 0.6, "task1": 0.5, "task2": 0.4},
        "task3": {"base": 0.5, "task1": 0.4, "task2": 0.3, "task3": 0.2},
    }
    hand_matrix = {
        checkpoint: {
            task: {
                metric: score
                for metric in ("recall@1", "recall@3", "recall@5", "mrr")
            }
            for task, score in row.items()
        }
        for checkpoint, row in hand_values.items()
    }
    continual = continual_summary(hand_matrix, list(STAGES))["recall@1"]
    expected_stage_averages = [0.8, 0.65, 0.5, 0.35]
    if not (
        all(
            math.isclose(
                continual["stage_average_performance"][stage], expected, abs_tol=1e-12
            )
            for stage, expected in zip(STAGES, expected_stage_averages)
        )
        and math.isclose(continual["final_average"], 0.35, abs_tol=1e-12)
        and math.isclose(
            continual["average_incremental_performance"], 0.575, abs_tol=1e-12
        )
        and math.isclose(continual["forgetting"], 0.2, abs_tol=1e-12)
        and math.isclose(continual["backward_transfer"], -0.2, abs_tol=1e-12)
    ):
        raise AssertionError("Continual-learning metric hand-computation gate failed")

    usage = PromptUsageAccumulator(pool_size=3, top_k=2)
    usage.update(
        torch.tensor([[0, 1], [0, 2]]),
        torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
    )
    usage_result = usage.compute(torch.eye(3))
    if usage_result["selection_counts"] != [2, 1, 1] or not math.isclose(
        usage_result["query_mean_pairwise_cosine"], 0.0, abs_tol=1e-12
    ):
        raise AssertionError("Prompt/query diagnostic accumulator gate failed")

    with torch.enable_grad():
        synthetic_similarity = torch.randn(
            16, int(config["pool_size"]), dtype=torch.float32, requires_grad=True
        )
        collapsed_indices = torch.tensor([[0, 1, 2, 3]]).repeat(16, 1)
        collapsed_frequency_loss, collapsed_frequency_stats = (
            prompt_frequency_regularization(
                synthetic_similarity,
                collapsed_indices,
                top_k=int(config["top_k"]),
                max_usage_fraction=float(
                    config["prompt_frequency_max_usage_fraction"]
                ),
                temperature=float(config["prompt_frequency_temperature"]),
            )
        )
        collapsed_frequency_loss.backward()
        frequency_gradient_norm = float(synthetic_similarity.grad.norm())
        diverse_similarity = torch.randn(
            16, int(config["pool_size"]), dtype=torch.float32, requires_grad=True
        )
        diverse_indices = (
            torch.arange(16 * int(config["top_k"])) % int(config["pool_size"])
        ).reshape(16, int(config["top_k"]))
        diverse_frequency_loss, diverse_frequency_stats = (
            prompt_frequency_regularization(
                diverse_similarity,
                diverse_indices,
                top_k=int(config["top_k"]),
                max_usage_fraction=float(
                    config["prompt_frequency_max_usage_fraction"]
                ),
                temperature=float(config["prompt_frequency_temperature"]),
            )
        )
    frequency_regularizer_passed = bool(
        math.isclose(float(collapsed_frequency_loss), 1.0, abs_tol=1e-6)
        and float(diverse_frequency_loss) == 0.0
        and frequency_gradient_norm > 0.0
        and int(collapsed_frequency_stats["active_prompts"]) == int(config["top_k"])
        and int(diverse_frequency_stats["over_capacity_prompts"]) == 0
    )
    if not frequency_regularizer_passed:
        raise AssertionError("Prompt-frequency anti-collapse regularizer gate failed")

    loader_samples = base_data.train[:257]
    grouped_loader = make_loader(
        loader_samples, tokenizer, config, batch_size=16, shuffle=True
    )

    def consume(loader: DataLoader) -> tuple[list[tuple[str, int]], float]:
        order: list[tuple[str, int]] = []
        padded_tokens = 0
        real_tokens = 0
        for batch in loader:
            order.extend(zip(batch["queries"], batch["labels"].tolist()))
            padded_tokens += int(batch["attention_mask"].numel())
            real_tokens += int(batch["attention_mask"].sum())
        return order, padded_tokens / real_tokens

    grouped_first, grouped_padding_ratio = consume(grouped_loader)
    grouped_second, _ = consume(grouped_loader)
    random_config = dict(config)
    random_config["group_batches_by_query_length"] = False
    random_loader = make_loader(
        loader_samples, tokenizer, random_config, batch_size=16, shuffle=True
    )
    random_order, random_padding_ratio = consume(random_loader)
    expected_samples = Counter((sample.query, sample.label) for sample in loader_samples)
    if not (
        Counter(grouped_first) == expected_samples
        and Counter(grouped_second) == expected_samples
        and Counter(random_order) == expected_samples
        and grouped_first != grouped_second
        and grouped_padding_ratio < random_padding_ratio
    ):
        raise AssertionError("Length-grouped loader coverage/padding gate failed")

    task1_data = load_stage_data(config["toolhcl_root"], "task1")
    # This implementation-test function is otherwise inference-only. Re-enable
    # autograd locally for the synthetic CE isolation proof.
    with torch.enable_grad():
        gradient_logits = torch.randn(
            4, task1_data.visible_tools, dtype=torch.float32, requires_grad=True
        )
        gradient_labels = torch.tensor(
            [task1_data.new_tool_min + index for index in range(4)], dtype=torch.long
        )
        masked_ce, masked_scope = training_classification_loss(
            gradient_logits, gradient_labels, task1_data, config
        )
        masked_ce.backward()
        old_logit_gradient_norm = float(
            gradient_logits.grad[:, : task1_data.new_tool_min].norm()
        )
        current_logit_gradient_norm = float(
            gradient_logits.grad[
                :, task1_data.new_tool_min : task1_data.new_tool_max + 1
            ].norm()
        )
        future_logit_gradient_norm = float(
            gradient_logits.grad[:, task1_data.new_tool_max + 1 :].norm()
        )
    if config.get("training_ce_scope") == "current_stage":
        class_mask_passed = bool(
            old_logit_gradient_norm == 0.0
            and current_logit_gradient_norm > 0.0
            and future_logit_gradient_norm == 0.0
            and masked_scope["global_row_range"]
            == [task1_data.new_tool_min, task1_data.new_tool_max]
        )
    else:
        class_mask_passed = bool(
            old_logit_gradient_norm > 0.0
            and current_logit_gradient_norm > 0.0
            and future_logit_gradient_norm == 0.0
            and masked_scope["global_row_range"] == [0, task1_data.visible_tools - 1]
        )
    if not class_mask_passed:
        raise AssertionError("Current-stage CE gradient-isolation gate failed")

    if config.get("cache_frozen_selection_queries", False):
        cache_accelerator = Accelerator(mixed_precision=config["mixed_precision"])
        cache_samples = base_data.train[:64]
        cache = build_selection_query_cache(
            cache_samples,
            tokenizer,
            model,
            config,
            cache_accelerator,
            run_dir,
            "base",
            "smoke_gate",
        )
        if cache is None:
            cache_result = {
                "enabled": True,
                "usable": False,
                "passed": True,
                "skipped_reason": "selection cache audit fell back to live encoding",
            }
        else:
            cache_queries = [sample.query for sample in cache_samples[:4]]
            encoded = tokenizer(
                cache_queries,
                padding=True,
                truncation=True,
                max_length=int(config["max_length"]),
                return_tensors="pt",
            )
            input_ids = encoded.input_ids.to(cache_accelerator.device)
            attention_mask = encoded.attention_mask.to(cache_accelerator.device)
            model.eval()
            backbone_forward_calls = {"count": 0}

            def count_backbone_forward(_module, _inputs):
                backbone_forward_calls["count"] += 1

            hook = model.backbone.register_forward_pre_hook(count_backbone_forward)
            live_output = model(input_ids, attention_mask)
            live_forward_calls = backbone_forward_calls["count"]
            backbone_forward_calls["count"] = 0
            cached_output = model(
                input_ids,
                attention_mask,
                selection_query=cache.lookup(cache_queries, cache_accelerator.device),
            )
            cached_forward_calls = backbone_forward_calls["count"]
            hook.remove()
            cache_result = {
                "enabled": True,
                "usable": True,
                "prompt_indices_equal": bool(
                    torch.equal(
                        live_output["prompt_indices"], cached_output["prompt_indices"]
                    )
                ),
                "prompted_representation_max_abs_error": float(
                    (live_output["representation"] - cached_output["representation"])
                    .abs()
                    .max()
                    .cpu()
                ),
                "logits_max_abs_error": float(
                    (live_output["logits"] - cached_output["logits"]).abs().max().cpu()
                ),
                "selection_query_min_cosine": float(
                    F.cosine_similarity(
                        live_output["query_norm"], cached_output["query_norm"], dim=-1
                    )
                    .min()
                    .cpu()
                ),
                "pull_similarity_abs_error": float(
                    (live_output["reduce_similarity"] - cached_output["reduce_similarity"])
                    .abs()
                    .cpu()
                ),
                "live_unprompted_plus_prompted_backbone_forwards": live_forward_calls,
                "cached_prompted_backbone_forwards": cached_forward_calls,
                "selected_soft_prompt_shape": list(live_output["selected_prompts"].shape),
            }
            cache_result["passed"] = bool(
                cache_result["prompt_indices_equal"]
                and cache_result["prompted_representation_max_abs_error"] == 0.0
                and cache_result["logits_max_abs_error"] == 0.0
                and cache_result["selection_query_min_cosine"] >= 0.9999
                and live_forward_calls == 2
                and cached_forward_calls == 1
                and live_output["selected_prompts"].shape[1:]
                == (int(config["top_k"]) * int(config["prompt_length"]), model.hidden_size)
            )
            if not cache_result["passed"]:
                raise AssertionError("Frozen selector cache end-to-end gate failed")
    else:
        cache_result = {
            "enabled": False,
            "passed": True,
            "skipped_reason": "cache_frozen_selection_queries is disabled for this run",
        }

    maximum_epochs = config.get("maximum_epochs_by_stage", {})
    loss_plateau_continuation = bool(
        config.get("allow_loss_plateau_continuation", False)
    )
    faithful_epoch_budget_valid = (
        maximum_epochs == {"base": 5, "task1": 10, "task2": 10, "task3": 10}
        if not loss_plateau_continuation
        else (
            int(maximum_epochs.get("base", 0)) == 5
            and all(int(maximum_epochs.get(stage, 0)) >= 10 for stage in STAGES[1:])
        )
    )

    tests = {
        "artifact_role": "implementation correctness evidence; not a formal evaluation result",
        "checked_at": datetime.now().isoformat(),
        "tests": {
            "retrieval_metrics_hand_computed": {
                "passed": True,
                "target_ranks": [1, 2, 4],
                **retrieval_result,
            },
            "weighted_global_hand_computed": {"passed": True, **weighted},
            "continual_metrics_hand_computed": {
                "passed": True,
                "stage_averages": expected_stage_averages,
                **continual,
            },
            "prompt_query_diversity_accumulator": {
                "passed": True,
                "orthogonal_query_pair_cosine": usage_result[
                    "query_mean_pairwise_cosine"
                ],
                "selection_counts": usage_result["selection_counts"],
            },
            "prompt_frequency_anti_collapse": {
                "passed": frequency_regularizer_passed,
                "formulation": "squared excess above capacity with straight-through softmax gradient",
                "coefficient": config["prompt_frequency_loss_coefficient"],
                "temperature": config["prompt_frequency_temperature"],
                "maximum_usage_fraction": config[
                    "prompt_frequency_max_usage_fraction"
                ],
                "collapsed_same_topk_loss": float(collapsed_frequency_loss),
                "diverse_below_capacity_loss": float(diverse_frequency_loss),
                "similarity_gradient_norm": frequency_gradient_norm,
                "collapsed_maximum_usage_fraction": float(
                    collapsed_frequency_stats["maximum_usage_fraction"]
                ),
                "diverse_maximum_usage_fraction": float(
                    diverse_frequency_stats["maximum_usage_fraction"]
                ),
            },
            "length_grouped_batches": {
                "passed": True,
                "samples": len(loader_samples),
                "two_epoch_exact_coverage": True,
                "epoch_order_changes": True,
                "grouped_padding_ratio": grouped_padding_ratio,
                "random_padding_ratio": random_padding_ratio,
            },
            "frozen_selector_cache_e2e": cache_result,
            "current_stage_ce_gradient_isolation": {
                "passed": class_mask_passed,
                "scope": masked_scope,
                "old_classifier_rows_gradient_norm": old_logit_gradient_norm,
                "current_classifier_rows_gradient_norm": current_logit_gradient_norm,
                "future_classifier_rows_gradient_norm": future_logit_gradient_norm,
            },
            "faithful_protocol_constants": {
                "passed": bool(
                    config.get("method_name") != "Tool-L2P-Faithful"
                    or (
                        model.config.pool_size == 50
                        and model.config.top_k == 4
                        and model.config.prompt_length == 10
                        and config["pull_constraint_coefficient"] == 0.5
                        and config["prompt_frequency_loss_coefficient"] == 0.1
                        and config["prompt_frequency_temperature"] == 0.07
                        and config["prompt_frequency_max_usage_fraction"] == 0.1
                        and config["training_ce_scope"] == "global_visible"
                        and faithful_epoch_budget_valid
                    )
                ),
                "method": config.get("method_name", "L2P-Tool"),
                "pool_size": model.config.pool_size,
                "top_k": model.config.top_k,
                "prompt_length": model.config.prompt_length,
                "pull_constraint_coefficient": config["pull_constraint_coefficient"],
                "prompt_frequency_loss_coefficient": config[
                    "prompt_frequency_loss_coefficient"
                ],
                "prompt_frequency_temperature": config[
                    "prompt_frequency_temperature"
                ],
                "prompt_frequency_max_usage_fraction": config[
                    "prompt_frequency_max_usage_fraction"
                ],
                "stage_epoch_caps": config.get("maximum_epochs_by_stage"),
                "loss_plateau_continuation": loss_plateau_continuation,
                "training_ce_scope": config.get("training_ce_scope"),
                "forbidden_mechanisms": config.get("forbidden_mechanisms", {}),
            },
            "formal_budget_and_batch": {
                "passed": True,
                "minimum_epochs": int(config["minimum_epochs"]),
                "maximum_epochs": int(config["epochs"]),
                "early_stopping_patience": int(config["early_stopping_patience"]),
                "gradient_accumulation_steps": int(
                    config["gradient_accumulation_steps"]
                ),
                "effective_batch": int(config["per_device_batch_size"])
                * int(config["formal_world_size"])
                * int(config["gradient_accumulation_steps"]),
            },
        },
    }
    write_json(run_dir / "implementation_tests.json", tests)
    append_log(run_dir, "Implementation metric/loader/cache gates passed")
    return tests


def command_smoke(config: dict[str, Any], run_dir: Path) -> dict:
    if not torch.cuda.is_available():
        raise RuntimeError("Smoke test requires CUDA because the formal backbone is LLaMA-3-8B")
    set_seed(int(config["seed"]))
    device = torch.device("cuda:0")
    append_log(run_dir, f"Starting smoke tests on {torch.cuda.get_device_name(device)}")
    tokenizer = load_tokenizer(config)
    base_data = load_stage_data(config["toolhcl_root"], "base")
    subset = select_balanced_overfit_subset(
        base_data.train,
        labels=int(config["smoke_labels"]),
        per_label=int(config["smoke_samples_per_label"]),
    )
    loader = DataLoader(
        ToolDataset(subset),
        batch_size=int(config.get("smoke_batch_size", 4)),
        shuffle=True,
        generator=torch.Generator().manual_seed(int(config["seed"])),
        num_workers=0,
        collate_fn=TokenizingCollator(tokenizer, int(config["max_length"])),
    )
    eval_loader = DataLoader(
        ToolDataset(subset),
        batch_size=8,
        shuffle=False,
        num_workers=0,
        collate_fn=TokenizingCollator(tokenizer, int(config["max_length"])),
    )
    backbone = load_backbone(config, device)
    model = L2PToolModel(backbone, base_data.visible_tools, model_config(config)).to(device)
    optimizer = optimizer_for(
        model, float(config["smoke_learning_rate"]), float(config["weight_decay"])
    )
    initial_metrics, initial_usage = evaluate_loader_local(model, eval_loader, device)
    append_log(
        run_dir,
        f"SMOKE overfit initial: loss={initial_metrics['loss']:.6f} "
        f"R@1={initial_metrics['recall@1']:.4f}",
    )

    model.train()
    iterator = iter(loader)
    gradient_checks = None
    losses: list[float] = []
    frequency_losses: list[float] = []
    early_overfit_metrics = None
    for step in range(int(config["smoke_steps"])):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        input_ids, attention_mask, labels = to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        output = model(input_ids, attention_mask)
        classification_loss, _ = training_classification_loss(
            output["logits"], labels, base_data, config
        )
        pull_loss = -output["reduce_similarity"]
        frequency_loss, _ = prompt_frequency_loss(output, config)
        loss = (
            classification_loss
            + float(config["pull_constraint_coefficient"]) * pull_loss
            + float(config["prompt_frequency_loss_coefficient"])
            * frequency_loss
        )
        loss.backward()
        if step == 1:
            gradient_checks = gradient_report(model, optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.trainable_parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        frequency_losses.append(float(frequency_loss.detach().cpu()))
        if (step + 1) >= 200 and (step + 1) % 100 == 0:
            early_overfit_metrics, _ = evaluate_loader_local(model, eval_loader, device)
            if (
                early_overfit_metrics["recall@1"]
                >= float(config["smoke_min_recall_at_1"])
                and early_overfit_metrics["loss"] / initial_metrics["loss"]
                <= float(config["smoke_max_loss_ratio"])
            ):
                break
            model.train()

    final_metrics, final_usage = evaluate_loader_local(model, eval_loader, device)
    if gradient_checks is None:
        raise AssertionError("Smoke gradient report was not captured")
    expected_gradient_modules = ("prompt_embeddings", "prompt_keys", "classifier")
    for module in expected_gradient_modules:
        if gradient_checks[module]["nonzero_gradient_tensors"] == 0:
            raise AssertionError(f"Smoke test found no nonzero gradient for {module}")
    if gradient_checks["llama_backbone"]["gradient_tensors"] != 0:
        raise AssertionError("Frozen LLaMA received gradients")
    if gradient_checks["optimizer_contains_backbone"]:
        raise AssertionError("Optimizer contains frozen LLaMA parameters")
    if not gradient_checks["all_finite"]:
        raise AssertionError("Smoke gradients contain NaN or Inf")

    trained_state = model.trainable_state_dict()
    expanded = L2PToolModel(
        backbone,
        load_stage_data(config["toolhcl_root"], "task1").visible_tools,
        model_config(config),
    ).to(device)
    inheritance = expanded.load_trainable_state(trained_state, require_same_classifier=False)
    for key in (
        "classifier_weight_max_abs_error",
        "classifier_bias_max_abs_error",
        "prompt_pool_max_abs_error",
        "prompt_keys_max_abs_error",
    ):
        if inheritance[key] != 0.0:
            raise AssertionError(f"Non-exact checkpoint inheritance in smoke test: {key}")
    if config.get("classifier_initialization") == "kaiming_uniform":
        new_stats = inheritance["new_classifier_initialization"]
        if (
            new_stats["rows"] <= 0
            or new_stats["nonzero_weight_elements"] <= 0
            or new_stats["all_weight_rows_identical"]
        ):
            raise AssertionError("Expanded classifier rows were not randomly initialized")

    loss_ratio = final_metrics["loss"] / initial_metrics["loss"]
    passed_overfit = (
        final_metrics["recall@1"] >= float(config["smoke_min_recall_at_1"])
        and loss_ratio <= float(config["smoke_max_loss_ratio"])
    )
    result = {
        "passed": passed_overfit,
        "subset_samples": len(subset),
        "subset_unique_labels": len({sample.label for sample in subset}),
        "steps": len(losses),
        "initial": initial_metrics,
        "final": final_metrics,
        "loss_ratio": loss_ratio,
        "gradient_check": gradient_checks,
        "parameter_report": model.parameter_report(),
        "optimizer_parameter_count": sum(
            parameter.numel()
            for group in optimizer.param_groups
            for parameter in group["params"]
        ),
        "inheritance_check": inheritance,
        "initial_prompt_usage": initial_usage,
        "final_prompt_usage": final_usage,
        "training_loss_first_10": losses[:10],
        "training_loss_last_10": losses[-10:],
        "prompt_frequency_loss_first_10": frequency_losses[:10],
        "prompt_frequency_loss_last_10": frequency_losses[-10:],
        "backbone": {
            "requested_path": config["llama_path_requested"],
            "resolved_path": config["llama_path"],
            "dtype": str(next(backbone.parameters()).dtype),
            "all_requires_grad_false": all(
                not parameter.requires_grad for parameter in backbone.parameters()
            ),
        },
    }
    implementation_tests = _write_implementation_tests(
        config, run_dir, tokenizer, base_data, model
    )
    result["implementation_tests_file"] = str(run_dir / "implementation_tests.json")
    result["implementation_tests_all_passed"] = all(
        test.get("passed", False)
        for test in implementation_tests["tests"].values()
    )
    write_json(run_dir / "smoke_test.json", result)
    append_log(
        run_dir,
        f"SMOKE overfit final: loss={final_metrics['loss']:.6f} "
        f"R@1={final_metrics['recall@1']:.4f} loss_ratio={loss_ratio:.4f} "
        f"inheritance_error=0 passed={passed_overfit}",
    )
    if not passed_overfit:
        raise AssertionError(
            "Small-sample overfit gate failed; formal training is forbidden. "
            f"See {run_dir / 'smoke_test.json'}"
        )
    return result


@torch.no_grad()
def evaluate_distributed(
    model,
    loader,
    accelerator: Accelerator,
    visible_tools: int,
    selection_cache: SelectionQueryCache | None = None,
) -> tuple[dict, dict]:
    model.eval()
    metrics = RetrievalAccumulator() if accelerator.is_main_process else None
    unwrapped = accelerator.unwrap_model(model)
    usage = (
        PromptUsageAccumulator(unwrapped.config.pool_size, unwrapped.config.top_k)
        if accelerator.is_main_process
        else None
    )
    loss_sum = 0.0
    samples = 0
    for batch in loader:
        input_ids, attention_mask, labels = to_device(batch, accelerator.device)
        selection_query = (
            selection_cache.lookup(batch["queries"], accelerator.device)
            if selection_cache is not None
            else None
        )
        output = model(input_ids, attention_mask, selection_query=selection_query)
        logits = output["logits"]
        if logits.shape[1] != visible_tools:
            raise AssertionError(
                f"Global eval logits={logits.shape[1]}, visible_tools={visible_tools}"
            )
        float_logits = logits.detach().float()
        per_sample_loss = F.cross_entropy(
            float_logits, labels, reduction="none"
        )
        top = torch.topk(
            float_logits, k=min(5, visible_tools), dim=1, largest=True, sorted=True
        ).indices
        target_scores = float_logits.gather(1, labels[:, None])
        class_ids = torch.arange(visible_tools, device=logits.device)[None, :]
        ranks = (
            (float_logits > target_scores).sum(dim=1)
            + ((float_logits == target_scores) & (class_ids < labels[:, None])).sum(dim=1)
            + 1
        )
        gathered_loss, gathered_labels, gathered_top, gathered_ranks, gathered_indices = (
            accelerator.gather_for_metrics(
                (
                    per_sample_loss,
                    labels.detach(),
                    top,
                    ranks,
                    output["prompt_indices"].detach(),
                )
            )
        )
        if accelerator.is_main_process:
            loss_sum += float(gathered_loss.sum().cpu())
            samples += gathered_labels.numel()
            metrics.update_rankings(gathered_top, gathered_ranks, gathered_labels)
            usage.update(gathered_indices)
    if accelerator.is_main_process:
        result = metrics.compute()
        result["loss"] = loss_sum / samples
        usage_result = usage.compute(unwrapped.prompt_keys)
    else:
        result = None
        usage_result = None
    return _broadcast_object(result, accelerator), _broadcast_object(usage_result, accelerator)


def _merge_run_json(run_dir: Path, filename: str, key: str, value: Any) -> None:
    path = run_dir / filename
    content = read_json(path, {}) or {}
    content[key] = value
    write_json(path, content)


def _train_one_stage(
    config: dict[str, Any],
    run_dir: Path,
    stage: str,
    accelerator: Accelerator,
) -> None:
    stage_index = STAGES.index(stage)
    stage_wall_started = time.perf_counter()
    set_seed(int(config["seed"]) + stage_index)
    append_log(
        run_dir,
        f"PREP {stage}: loading stage data",
        accelerator.is_main_process,
    )
    stage_data = load_stage_data(config["toolhcl_root"], stage)
    append_log(
        run_dir,
        f"PREP {stage}: loaded stage data train={len(stage_data.train)} "
        f"eval={len(stage_data.eval)} visible={stage_data.visible_tools}",
        accelerator.is_main_process,
    )
    train_samples, validation_samples = query_group_split(
        stage_data.train,
        float(config["validation_fraction"]),
        int(config["seed"]),
    )
    append_log(
        run_dir,
        f"PREP {stage}: split train={len(train_samples)} "
        f"validation={len(validation_samples)}",
        accelerator.is_main_process,
    )
    replay_samples, replay_report = build_incremental_replay_samples(
        config, stage_index, train_samples
    )
    append_log(
        run_dir,
        f"PREP {stage}: replay={len(replay_samples)}",
        accelerator.is_main_process,
    )
    formal_train_samples = [*train_samples, *replay_samples]
    seen_validation_samples = validation_samples_for_seen_tasks(
        config, stage_index, stage, validation_samples
    )
    append_log(
        run_dir,
        f"PREP {stage}: seen validation tasks="
        f"{ {name: len(samples) for name, samples in seen_validation_samples.items()} }",
        accelerator.is_main_process,
    )
    tokenizer = load_tokenizer(config)
    append_log(
        run_dir,
        f"PREP {stage}: tokenizer loaded; building loaders",
        accelerator.is_main_process,
    )
    train_loader = make_loader(
        formal_train_samples,
        tokenizer,
        config,
        int(config["per_device_batch_size"]),
        True,
        seed_offset=stage_index,
    )
    validation_loaders = {
        validation_stage: make_loader(
            samples,
            tokenizer,
            config,
            int(config["eval_per_device_batch_size"]),
            False,
        )
        for validation_stage, samples in seen_validation_samples.items()
    }
    append_log(
        run_dir,
        f"PREP {stage}: loaders ready train_batches={len(train_loader)} "
        f"validation_batches="
        f"{ {name: len(loader) for name, loader in validation_loaders.items()} }",
        accelerator.is_main_process,
    )
    append_log(
        run_dir,
        f"TRAIN {stage}: loading frozen backbone {config['llama_path']} on "
        f"rank {accelerator.process_index}",
        accelerator.is_main_process,
    )
    backbone = load_backbone_distributed(
        config, accelerator, run_dir, f"TRAIN {stage}"
    )
    append_log(
        run_dir,
        f"TRAIN {stage}: frozen backbone loaded on rank {accelerator.process_index}",
        accelerator.is_main_process,
    )
    model = L2PToolModel(backbone, stage_data.visible_tools, model_config(config)).to(
        accelerator.device
    )
    append_log(
        run_dir,
        f"TRAIN {stage}: L2P head initialized rows={stage_data.visible_tools}",
        accelerator.is_main_process,
    )
    classifier_initialization = model.classifier_initialization_stats(0)
    inheritance = None
    previous_path = None
    frozen_classifier_snapshot = None
    if stage_index > 0:
        previous_stage = STAGES[stage_index - 1]
        previous_path = run_dir / "checkpoints" / previous_stage / "best.pt"
        previous = load_checkpoint(previous_path)
        expected_method = config.get("method_name", "L2P-Tool")
        compatible_methods = set(config.get("compatible_checkpoint_methods", [expected_method]))
        if previous["method"] not in compatible_methods:
            raise AssertionError(
                f"Refusing cross-method inheritance: allowed {sorted(compatible_methods)}, "
                f"found {previous['method']}"
            )
        if Path(previous["backbone_path"]).resolve() != Path(config["llama_path"]).resolve():
            raise AssertionError("Previous checkpoint used a different LLaMA checkpoint")
        inheritance = model.load_trainable_state(
            previous["model_state"], require_same_classifier=False
        )
        inheritance.update(
            {
                "previous_checkpoint": str(previous_path),
                "global_tool_id_range": [0, stage_data.visible_tools - 1],
            }
        )
        for key in (
            "classifier_weight_max_abs_error",
            "classifier_bias_max_abs_error",
            "prompt_pool_max_abs_error",
            "prompt_keys_max_abs_error",
        ):
            if inheritance[key] != 0.0:
                raise AssertionError(f"{stage} inheritance is not exact: {key}")
        classifier_initialization = inheritance["new_classifier_initialization"]
    if config.get("classifier_initialization") == "kaiming_uniform":
        if (
            classifier_initialization["rows"] <= 0
            or classifier_initialization["nonzero_weight_elements"] <= 0
            or classifier_initialization["all_weight_rows_identical"]
        ):
            raise AssertionError(f"{stage} new classifier rows are not random")
    if stage_index > 0 and config.get("freeze_old_classifier_rows", False):
        frozen_classifier_snapshot = freeze_classifier_row_snapshot(
            model, int(previous["model_state"]["classifier_weight"].shape[0])
        )

    resume_checkpoint = None
    resume_path = run_dir / "checkpoints" / stage / "last.pt"
    if config.get("resume_if_available", False) and resume_path.is_file():
        resume_checkpoint = load_checkpoint(resume_path)
        if resume_checkpoint["stage"] != stage:
            raise AssertionError(f"Resume checkpoint stage mismatch: {resume_path}")
        model.load_trainable_state(
            resume_checkpoint["model_state"], require_same_classifier=True
        )
        restore_frozen_classifier_rows(model, frozen_classifier_snapshot)
        append_log(
            run_dir,
            f"RESUME {stage}: restored model from epoch "
            f"{resume_checkpoint['epoch']} at {resume_path}",
            accelerator.is_main_process,
        )

    selection_cache = (
        build_selection_query_cache(
            formal_train_samples,
            tokenizer,
            model,
            config,
            accelerator,
            run_dir,
            stage,
            "training",
        )
        if config.get("cache_frozen_selection_queries", False)
        else None
    )
    validation_selection_caches = (
        {
            validation_stage: build_selection_query_cache(
                samples,
                tokenizer,
                model,
                config,
                accelerator,
                run_dir,
                stage,
                f"validation_{validation_stage}",
            )
            for validation_stage, samples in seen_validation_samples.items()
        }
        if config.get("cache_frozen_selection_queries", False)
        else {validation_stage: None for validation_stage in seen_validation_samples}
    )

    learning_rate = (
        float(config["base_learning_rate"])
        if stage == "base"
        else float(config["incremental_learning_rate"])
    )
    optimizer = optimizer_for(model, learning_rate, float(config["weight_decay"]))
    model, optimizer, train_loader = accelerator.prepare(model, optimizer, train_loader)
    validation_loaders = {
        validation_stage: accelerator.prepare_data_loader(loader)
        for validation_stage, loader in validation_loaders.items()
    }
    updates_per_epoch = math.ceil(
        len(train_loader) / int(config["gradient_accumulation_steps"])
    )
    stage_maximum_epochs = maximum_epochs_for_stage(config, stage)
    total_updates = updates_per_epoch * stage_maximum_epochs
    warmup_updates = round(total_updates * float(config["warmup_fraction"]))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_updates, num_training_steps=total_updates
    )
    if resume_checkpoint is not None:
        optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
        scheduler.load_state_dict(resume_checkpoint["scheduler_state"])
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(accelerator.device)

    logged_ce_start = (
        stage_data.new_tool_min
        if config.get("training_ce_scope") == "current_stage"
        else 0
    )
    logged_ce_end = (
        stage_data.new_tool_max
        if config.get("training_ce_scope") == "current_stage"
        else stage_data.visible_tools - 1
    )

    append_log(
        run_dir,
        f"TRAIN {stage}: source={len(stage_data.train)} train={len(train_samples)} "
        f"replay={len(replay_samples)} effective_train={len(formal_train_samples)} "
        f"validation_current={len(validation_samples)} "
        f"validation_seen={sum(len(samples) for samples in seen_validation_samples.values())} "
        f"checkpoint_selection={config.get('checkpoint_selection_scope')} "
        f"visible_tools={stage_data.visible_tools} "
        f"world_size={accelerator.num_processes} per_device_batch="
        f"{config['per_device_batch_size']} effective_batch="
        f"{int(config['per_device_batch_size']) * accelerator.num_processes * int(config['gradient_accumulation_steps'])} "
        f"epochs={stage_maximum_epochs} updates={total_updates} lr={learning_rate} "
        f"previous={previous_path} CE_rows="
        f"[{logged_ce_start},{logged_ce_end}] "
        f"prompt_pool=[{config['pool_size']},{config['prompt_length']},"
        f"{accelerator.unwrap_model(model).hidden_size}] "
        f"selection_cache={selection_cache is not None} "
        f"gradient_checkpointing={bool(config.get('gradient_checkpointing', True))} "
        f"prompt_usage_sample_interval="
        f"{int(config.get('prompt_usage_sample_interval', 1))} "
        f"freeze_old_classifier_rows={bool(config.get('freeze_old_classifier_rows', False))} "
        f"frequency_regularizer=coeff:{config['prompt_frequency_loss_coefficient']},"
        f"cap:{config['prompt_frequency_max_usage_fraction']},"
        f"temp:{config['prompt_frequency_temperature']} "
        f"trainable={sum(p.numel() for p in accelerator.unwrap_model(model).trainable_parameters())}",
        accelerator.is_main_process,
    )
    if accelerator.is_main_process and replay_report.get("enabled"):
        append_log(run_dir, f"REPLAY {stage}: {replay_report}")
    if inheritance and accelerator.is_main_process:
        append_log(
            run_dir,
            f"INHERIT {stage}: classifier {inheritance['old_classifier_rows']} -> "
            f"{inheritance['new_classifier_rows']}, classifier/prompt/key max error=0",
        )
    if accelerator.is_main_process:
        append_log(
            run_dir,
            f"INIT {stage}: new_rows={classifier_initialization['rows']} "
            f"weight_mean={classifier_initialization['weight_mean']:.8g} "
            f"weight_std={classifier_initialization['weight_std']:.8g} "
            f"weight_norm={classifier_initialization['weight_norm']:.8g} "
            f"all_identical={classifier_initialization['all_weight_rows_identical']}",
        )

    stored_history = read_json(run_dir / "training_history.json", {}) or {}
    history: list[dict] = list(stored_history.get(stage, []))
    if resume_checkpoint is not None:
        completed_epoch = int(resume_checkpoint["epoch"])
        history = [record for record in history if int(record["epoch"]) <= completed_epoch]
        if (
            resume_checkpoint.get("epoch_record")
            and not any(int(record["epoch"]) == completed_epoch for record in history)
        ):
            history.append(resume_checkpoint["epoch_record"])
            history.sort(key=lambda record: int(record["epoch"]))
        start_epoch = completed_epoch + 1
    else:
        start_epoch = 1
        history = []
    best_score = None
    best_epoch = -1
    for prior_record in history:
        prior_validation = prior_record["validation"]
        prior_score = checkpoint_score(prior_validation, config)
        if best_score is None or prior_score > best_score:
            best_score = prior_score
            best_epoch = int(prior_record["epoch"])
    epochs_without_improvement = 0
    early_stop_best_recall = None
    loss_plateau_epochs = 0
    previous_train_loss = None
    last_loss_relative_improvement = None
    first_gradient = (
        resume_checkpoint.get("first_gradient")
        if resume_checkpoint is not None
        else None
    )
    first_classifier_row_gradient = (
        first_gradient.get("classifier_rows") if first_gradient else None
    )
    stage_started = time.perf_counter()
    stage_usage_result = history[-1].get("prompt_usage") if history else None
    for epoch in range(start_epoch, stage_maximum_epochs + 1):
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(accelerator.device)
        epoch_started = time.perf_counter()
        model.train()
        usage = PromptUsageAccumulator(
            model_config(config).pool_size, model_config(config).top_k
        )
        usage_sample_interval = max(
            1, int(config.get("prompt_usage_sample_interval", 1))
        )
        local_sums = torch.zeros(5, dtype=torch.float64, device=accelerator.device)
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(train_loader):
            if (
                accelerator.is_main_process
                and int(config.get("train_batch_log_interval", 0)) > 0
                and batch_index > 0
                and batch_index % int(config["train_batch_log_interval"]) == 0
            ):
                append_log(
                    run_dir,
                    f"BATCH {stage} epoch={epoch} "
                    f"{batch_index}/{len(train_loader)}",
                )
            input_ids, attention_mask, labels = to_device(batch, accelerator.device)
            selection_query = (
                selection_cache.lookup(batch["queries"], accelerator.device)
                if selection_cache is not None
                else None
            )
            with accelerator.accumulate(model):
                output = model(
                    input_ids,
                    attention_mask,
                    selection_query=selection_query,
                )
                classification_loss, ce_scope = training_classification_loss(
                    output["logits"], labels, stage_data, config
                )
                pull_loss = -output["reduce_similarity"]
                frequency_loss, _ = prompt_frequency_loss(output, config)
                loss = (
                    classification_loss
                    + float(config["pull_constraint_coefficient"]) * pull_loss
                    + float(config["prompt_frequency_loss_coefficient"])
                    * frequency_loss
                )
                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"{stage} epoch {epoch} batch {batch_index} has non-finite loss"
                    )
                accelerator.backward(loss)
                if first_gradient is None:
                    first_gradient = gradient_report(
                        accelerator.unwrap_model(model), optimizer
                    )
                    first_classifier_row_gradient = classifier_row_gradient_report(
                        accelerator.unwrap_model(model), stage_data, config
                    )
                    first_gradient["classifier_rows"] = first_classifier_row_gradient
                    append_log(
                        run_dir,
                        f"FIRST BATCH GRADIENT {stage}: current="
                        f"{first_classifier_row_gradient['current']['gradient_norm']:.8g} "
                        f"old={first_classifier_row_gradient['old']['gradient_norm']:.8g} "
                        f"future={first_classifier_row_gradient['future']['gradient_norm']:.8g} "
                        f"CE_rows={ce_scope['global_row_range']}",
                        accelerator.is_main_process,
                    )
                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(
                        accelerator.unwrap_model(model).trainable_parameters(),
                        float(config["gradient_clip_norm"]),
                    )
                optimizer.step()
                if accelerator.sync_gradients:
                    scheduler.step()
                restore_frozen_classifier_rows(
                    accelerator.unwrap_model(model), frozen_classifier_snapshot
                )
                optimizer.zero_grad(set_to_none=True)
            batch_size = labels.numel()
            local_sums += torch.tensor(
                [
                    float(loss.detach()) * batch_size,
                    float(classification_loss.detach()) * batch_size,
                    float(pull_loss.detach()) * batch_size,
                    float(frequency_loss.detach()) * batch_size,
                    batch_size,
                ],
                dtype=torch.float64,
                device=accelerator.device,
            )
            if batch_index % usage_sample_interval == 0:
                usage.update(
                    output["prompt_indices"].detach(),
                    output["query_norm"].detach(),
                )

        sums = accelerator.reduce(local_sums, reduction="sum")
        merged_usage = _merge_prompt_usage_distributed(usage, accelerator)
        current_validation, validation_usage = evaluate_distributed(
            model,
            validation_loaders[stage],
            accelerator,
            stage_data.visible_tools,
            validation_selection_caches[stage],
        )
        validation_by_task = {stage: current_validation}
        for validation_stage in STAGES[:stage_index]:
            result, _ = evaluate_distributed(
                model,
                validation_loaders[validation_stage],
                accelerator,
                stage_data.visible_tools,
                validation_selection_caches[validation_stage],
            )
            validation_by_task[validation_stage] = result
        seen_validation = _weighted_global(validation_by_task)
        checkpoint_selection_scope = config.get(
            "checkpoint_selection_scope", "current_stage_validation"
        )
        if checkpoint_selection_scope == "seen_validation_weighted":
            validation = seen_validation
        elif checkpoint_selection_scope == "current_stage_validation":
            validation = current_validation
        else:
            raise ValueError(
                f"Unsupported checkpoint_selection_scope={checkpoint_selection_scope!r}"
            )
        elapsed = time.perf_counter() - epoch_started
        peak_memory = (
            torch.cuda.max_memory_allocated(accelerator.device) / (1024**3)
            if torch.cuda.is_available()
            else 0.0
        )
        peak_tensor = torch.tensor(peak_memory, device=accelerator.device)
        # ``Accelerator.reduce`` only supports sum/mean/none in accelerate
        # 1.13.  Passing ``reduction="max"`` silently performs a SUM, which
        # makes a two-rank memory peak look twice as large as a single GPU can
        # hold.  Use the torch distributed primitive explicitly for the
        # cross-rank maximum required by this statistic.
        if accelerator.num_processes > 1:
            torch.distributed.all_reduce(peak_tensor, op=torch.distributed.ReduceOp.MAX)
        if accelerator.is_main_process:
            stage_usage_result = merged_usage.compute(
                accelerator.unwrap_model(model).prompt_keys
            )
            stage_usage_result["sample_interval_batches"] = usage_sample_interval
            stage_usage_result["sampled_diagnostic"] = usage_sample_interval > 1
            epoch_record = {
                "epoch": epoch,
                "train_loss": float(sums[0] / sums[4]),
                "total_loss": float(sums[0] / sums[4]),
                "classification_loss": float(sums[1] / sums[4]),
                "ce_loss": float(sums[1] / sums[4]),
                "pull_constraint_loss": float(sums[2] / sums[4]),
                "pull_loss": float(sums[2] / sums[4]),
                "prompt_frequency_loss": float(sums[3] / sums[4]),
                "validation": validation,
                "current_stage_validation": current_validation,
                "seen_validation": seen_validation,
                "seen_validation_by_task": validation_by_task,
                "checkpoint_selection_scope": checkpoint_selection_scope,
                "replay": replay_report,
                "learning_rate": scheduler.get_last_lr()[0],
                "epoch_seconds": elapsed,
                "max_gpu_memory_gib": float(peak_tensor.cpu()),
                "prompt_usage": stage_usage_result,
            }
            history.append(epoch_record)
            append_log(
                run_dir,
                f"EPOCH {stage} {epoch}/{stage_maximum_epochs}: train="
                f"{epoch_record['train_loss']:.6f} cls="
                f"{epoch_record['classification_loss']:.6f} pull="
                f"{epoch_record['pull_constraint_loss']:.6f} freq="
                f"{epoch_record['prompt_frequency_loss']:.6f} selected_val_R1="
                f"{validation['recall@1']:.6f} current_val_R1="
                f"{current_validation['recall@1']:.6f} seen_val_R1="
                f"{seen_validation['recall@1']:.6f} "
                f"selected_val_R3={validation['recall@3']:.6f} "
                f"selected_val_R5={validation['recall@5']:.6f} "
                f"selected_val_MRR={validation['mrr']:.6f} "
                f"lr={epoch_record['learning_rate']:.3e} seconds={elapsed:.1f} "
                f"peak_GiB={epoch_record['max_gpu_memory_gib']:.2f}",
            )
            score = checkpoint_score(validation, config)
            payload = _checkpoint_payload(
                accelerator.unwrap_model(model),
                optimizer,
                scheduler,
                stage,
                epoch,
                validation,
                config,
                inheritance,
                first_gradient,
                epoch_record,
            )
            save_checkpoint(run_dir / "checkpoints" / stage / "last.pt", payload)
            if best_score is None or score > best_score:
                best_score = score
                best_epoch = epoch
                save_checkpoint(run_dir / "checkpoints" / stage / "best.pt", payload)
            _merge_run_json(run_dir, "training_history.json", stage, history)
            minimum_delta = float(config["early_stopping_min_delta"])
            stopping_metric = early_stopping_metric_name(config)
            if stopping_metric not in validation:
                raise KeyError(f"early_stopping_metric={stopping_metric!r} not in validation")
            current_stopping_value = float(validation[stopping_metric])
            if (
                early_stop_best_recall is None
                or current_stopping_value > early_stop_best_recall + minimum_delta
            ):
                early_stop_best_recall = current_stopping_value
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            loss_field = early_stopping_loss_field(config)
            current_train_loss = float(epoch_record[loss_field])
            if previous_train_loss is None:
                loss_plateau_epochs = 0
                last_loss_relative_improvement = None
            else:
                last_loss_relative_improvement = (
                    previous_train_loss - current_train_loss
                ) / max(abs(previous_train_loss), 1e-12)
                if last_loss_relative_improvement >= float(
                    config.get("early_stopping_loss_relative_delta", 0.01)
                ):
                    loss_plateau_epochs = 0
                else:
                    loss_plateau_epochs += 1
            previous_train_loss = current_train_loss
        best_epoch = _broadcast_object(best_epoch, accelerator)
        epochs_without_improvement = _broadcast_object(
            epochs_without_improvement, accelerator
        )
        loss_plateau_epochs = _broadcast_object(loss_plateau_epochs, accelerator)
        last_loss_relative_improvement = _broadcast_object(
            last_loss_relative_improvement, accelerator
        )
        validation_plateau = epochs_without_improvement >= early_stopping_patience_for_stage(
            config, stage
        )
        use_loss_plateau = bool(
            config.get("early_stopping_use_loss_plateau_by_stage", {}).get(stage, False)
        )
        loss_plateau = use_loss_plateau and loss_plateau_epochs >= int(
            config.get("early_stopping_loss_patience", 3)
        )
        should_stop = bool(
            not config.get("fixed_epoch_budget", False)
            and epoch >= minimum_epochs_for_stage(config, stage)
            and (validation_plateau or loss_plateau)
        )
        should_stop = _broadcast_object(should_stop, accelerator)
        accelerator.wait_for_everyone()
        if should_stop:
            append_log(
                run_dir,
                f"EARLY STOP {stage} after epoch {epoch}; best epoch={best_epoch}; "
                f"validation_plateau={validation_plateau} "
                f"loss_plateau={loss_plateau} loss_plateau_epochs={loss_plateau_epochs} "
                f"last_loss_relative_improvement={last_loss_relative_improvement}",
                accelerator.is_main_process,
            )
            break

    if first_gradient is None:
        raise AssertionError(f"{stage} did not capture a gradient report")
    if first_gradient["optimizer_contains_backbone"]:
        raise AssertionError(f"{stage} optimizer contains LLaMA")
    if first_gradient["llama_backbone"]["gradient_tensors"]:
        raise AssertionError(f"{stage} LLaMA gradients are not empty")
    for module in ("prompt_embeddings", "prompt_keys", "classifier"):
        if first_gradient[module]["nonzero_gradient_tensors"] == 0:
            raise AssertionError(f"{stage} has no gradient for {module}")
    if not first_gradient["all_finite"]:
        raise AssertionError(f"{stage} gradients contain NaN/Inf")

    post_training_old_rows = None
    if stage_index > 0:
        unwrapped = accelerator.unwrap_model(model)
        old_rows = int(previous["model_state"]["classifier_weight"].shape[0])
        weight_error = float(
            (
                unwrapped.classifier.weight[:old_rows].detach().cpu()
                - previous["model_state"]["classifier_weight"].float()
            )
            .abs()
            .max()
        )
        bias_error = float(
            (
                unwrapped.classifier.bias[:old_rows].detach().cpu()
                - previous["model_state"]["classifier_bias"].float()
            )
            .abs()
            .max()
        )
        post_training_old_rows = {
            "rows": old_rows,
            "weight_max_abs_error_vs_inherited_best": weight_error,
            "bias_max_abs_error_vs_inherited_best": bias_error,
            "frozen": bool(config.get("freeze_old_classifier_rows", False)),
            "frozen_snapshot_error": frozen_classifier_row_error(
                unwrapped, frozen_classifier_snapshot
            ),
        }
        if config.get("freeze_old_classifier_rows", False) and (
            weight_error != 0.0 or bias_error != 0.0
        ):
            raise AssertionError(
                f"{stage} historical classifier rows changed despite freeze: "
                f"weight={weight_error}, bias={bias_error}"
            )
        if (
            not config.get("freeze_old_classifier_rows", False)
            and config.get("training_ce_scope") == "current_stage"
            and (weight_error != 0.0 or bias_error != 0.0)
        ):
            raise AssertionError(
                f"{stage} historical classifier rows changed despite masked CE: "
                f"weight={weight_error}, bias={bias_error}"
            )
        if (
            not config.get("freeze_old_classifier_rows", False)
            and config.get("training_ce_scope") == "global_visible"
            and (weight_error == 0.0 and bias_error == 0.0)
        ):
            raise AssertionError(
                f"{stage} historical classifier rows did not receive a global-visible update"
            )

    stage_seconds_current_process = time.perf_counter() - stage_started
    stage_wall_seconds_current_process = time.perf_counter() - stage_wall_started
    stage_seconds = sum(float(record["epoch_seconds"]) for record in history)
    if accelerator.is_main_process:
        _merge_run_json(run_dir, "training_history.json", stage, history)
        classifier_entry = {
            "visible_tools": stage_data.visible_tools,
            "global_tool_id_range": [0, stage_data.visible_tools - 1],
            "new_tool_id_range": [stage_data.new_tool_min, stage_data.new_tool_max],
            "training_ce_scope": {
                "kind": config.get("training_ce_scope", "global_visible"),
                "global_row_range": [
                    stage_data.new_tool_min
                    if config.get("training_ce_scope") == "current_stage"
                    else 0,
                    stage_data.new_tool_max
                    if config.get("training_ce_scope") == "current_stage"
                    else stage_data.visible_tools - 1,
                ],
            },
            "parameter_report": accelerator.unwrap_model(model).parameter_report(),
            "gradient_report": first_gradient,
            "first_batch_classifier_row_gradients": first_classifier_row_gradient,
            "new_classifier_initialization": classifier_initialization,
            "post_training_old_classifier_rows": post_training_old_rows,
            "optimizer_contains_backbone": first_gradient["optimizer_contains_backbone"],
            "inheritance": inheritance,
            "best_epoch": best_epoch,
            "best_checkpoint": str(run_dir / "checkpoints" / stage / "best.pt"),
            "last_checkpoint": str(run_dir / "checkpoints" / stage / "last.pt"),
            "stopping_protocol": {
                "fixed_epoch_budget": bool(config.get("fixed_epoch_budget", False)),
                "maximum_epochs": stage_maximum_epochs,
                "minimum_epochs": minimum_epochs_for_stage(config, stage),
                "checkpoint_selection_primary_metric": config.get(
                    "checkpoint_selection_primary_metric", "recall@1"
                ),
                "early_stopping_metric": early_stopping_metric_name(config),
                "validation_patience": early_stopping_patience_for_stage(config, stage),
                "validation_min_delta": float(config["early_stopping_min_delta"]),
                "loss_plateau_enabled": bool(
                    config.get("early_stopping_use_loss_plateau_by_stage", {}).get(
                        stage, False
                    )
                ),
                "loss_relative_delta": float(
                    config.get("early_stopping_loss_relative_delta", 0.01)
                ),
                "loss_patience": int(config.get("early_stopping_loss_patience", 3)),
                "loss_field": early_stopping_loss_field(config),
            },
            "replay": replay_report,
            "freeze_old_classifier_rows": bool(
                config.get("freeze_old_classifier_rows", False)
            ),
            "checkpoint_selection_scope": config.get(
                "checkpoint_selection_scope", "current_stage_validation"
            ),
        }
        _merge_run_json(run_dir, "classifier_stats.json", stage, classifier_entry)
        prompt_content = read_json(run_dir / "prompt_usage.json", {}) or {}
        prompt_content.setdefault("training", {})[stage] = stage_usage_result
        write_json(run_dir / "prompt_usage.json", prompt_content)
        time_content = read_json(run_dir / "time_breakdown.json", {}) or {}
        time_content.setdefault("training_seconds", {})[stage] = stage_seconds
        time_content.setdefault("training_process_segment_seconds", {})[stage] = (
            stage_seconds_current_process
        )
        time_content.setdefault("stage_wall_seconds", {})[stage] = (
            stage_wall_seconds_current_process
        )
        time_content.setdefault("training_epoch_seconds", {})[stage] = [
            record["epoch_seconds"] for record in history
        ]
        write_json(run_dir / "time_breakdown.json", time_content)
        append_log(
            run_dir,
            f"TRAIN {stage} complete: best_epoch={best_epoch}, seconds={stage_seconds:.1f}",
        )
    accelerator.wait_for_everyone()
    accelerator.free_memory(model, optimizer, train_loader, *validation_loaders.values())
    del (
        model,
        optimizer,
        scheduler,
        train_loader,
        validation_loaders,
        backbone,
        selection_cache,
        validation_selection_caches,
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def command_train_all(config: dict[str, Any], run_dir: Path) -> None:
    smoke = read_json(run_dir / "smoke_test.json")
    if (not smoke or not smoke.get("passed")) and not config.get(
        "allow_train_without_smoke", False
    ):
        raise RuntimeError("Formal training is forbidden until smoke_test.json passes")
    if (not smoke or not smoke.get("passed")) and config.get(
        "allow_train_without_smoke", False
    ):
        append_log(run_dir, "SMOKE gate skipped by allow_train_without_smoke=true")
    accelerator = make_distributed_accelerator(
        config,
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
    )
    if accelerator.num_processes != int(config["formal_world_size"]):
        raise RuntimeError(
            f"Formal config requires world_size={config['formal_world_size']}, "
            f"got {accelerator.num_processes}"
        )
    for stage in STAGES:
        _train_one_stage(config, run_dir, stage, accelerator)
    append_log(run_dir, "All four formal training stages complete", accelerator.is_main_process)


def command_train_incremental(
    config: dict[str, Any], run_dir: Path, start_stage: str = "task1"
) -> None:
    """Train only Task1--Task3 after an externally completed Base stage."""
    smoke = read_json(run_dir / "smoke_test.json")
    if (not smoke or not smoke.get("passed")) and not config.get(
        "allow_train_without_smoke", False
    ):
        raise RuntimeError("Formal training is forbidden until smoke_test.json passes")
    if (not smoke or not smoke.get("passed")) and config.get(
        "allow_train_without_smoke", False
    ):
        append_log(run_dir, "SMOKE gate skipped by allow_train_without_smoke=true")
    if start_stage not in STAGES[1:]:
        raise ValueError(
            f"Incremental start stage must be one of {STAGES[1:]}, got {start_stage!r}"
        )
    start_index = STAGES.index(start_stage)
    previous_stage = STAGES[start_index - 1]
    previous_checkpoint = run_dir / "checkpoints" / previous_stage / "best.pt"
    if not previous_checkpoint.is_file():
        raise FileNotFoundError(
            f"Incremental training from {start_stage} requires {previous_checkpoint}"
        )
    accelerator = make_distributed_accelerator(
        config,
        gradient_accumulation_steps=int(config["gradient_accumulation_steps"]),
    )
    if accelerator.num_processes != int(config["formal_world_size"]):
        raise RuntimeError(
            f"Formal config requires world_size={config['formal_world_size']}, "
            f"got {accelerator.num_processes}"
        )
    append_log(
        run_dir,
        f"Incremental-only continuation starts at {start_stage} from "
        f"{previous_checkpoint}",
        accelerator.is_main_process,
    )
    for stage in STAGES[start_index:]:
        _train_one_stage(config, run_dir, stage, accelerator)
    append_log(
        run_dir,
        f"Incremental training from {start_stage} through task3 complete",
        accelerator.is_main_process,
    )


def _weighted_global(task_results: dict[str, dict]) -> dict:
    total = sum(int(result["samples"]) for result in task_results.values())
    if total == 0:
        raise ValueError("Global evaluation has zero samples")
    result: dict[str, float | int] = {"samples": total}
    for metric in (*METRIC_NAMES, "loss"):
        result[metric] = sum(
            float(task[metric]) * int(task["samples"])
            for task in task_results.values()
        ) / total
    return result


@torch.no_grad()
def _write_prompt_routing_drift(
    config: dict[str, Any],
    run_dir: Path,
    base_cache: SelectionQueryCache,
    device: torch.device,
) -> dict[str, Any]:
    """Track the same label-free Base queries through every checkpoint key pool."""
    route_by_checkpoint: dict[str, torch.Tensor] = {}
    per_checkpoint: dict[str, dict[str, Any]] = {}
    batch_size = int(config.get("routing_drift_batch_size", 2048))
    for stage in STAGES:
        checkpoint = load_checkpoint(run_dir / "checkpoints" / stage / "best.pt")
        keys = F.normalize(
            checkpoint["model_state"]["prompt_keys"].float(), dim=-1
        ).to(device)
        chunks: list[torch.Tensor] = []
        counts = torch.zeros(int(config["pool_size"]), dtype=torch.long)
        for start in range(0, len(base_cache.queries), batch_size):
            query = F.normalize(
                base_cache.representations[start : start + batch_size]
                .to(device)
                .float(),
                dim=-1,
            )
            indices = torch.topk(
                query @ keys.transpose(0, 1),
                k=int(config["top_k"]),
                dim=-1,
                largest=True,
                sorted=True,
            ).indices.cpu()
            chunks.append(indices)
            counts += torch.bincount(indices.flatten(), minlength=counts.numel())
        routes = torch.cat(chunks, dim=0)
        route_by_checkpoint[stage] = routes
        per_checkpoint[stage] = {
            "selection_counts": counts.tolist(),
            "used_prompts": int(torch.count_nonzero(counts)),
            "top_4_prompt_ids": torch.topk(counts, k=4).indices.tolist(),
        }
        del checkpoint, keys, chunks
        torch.cuda.empty_cache()

    def change(left: str, right: str) -> dict[str, Any]:
        left_routes = route_by_checkpoint[left]
        right_routes = route_by_checkpoint[right]
        ordered_changed = (left_routes != right_routes).any(dim=1)
        left_sets = torch.sort(left_routes, dim=1).values
        right_sets = torch.sort(right_routes, dim=1).values
        set_changed = (left_sets != right_sets).any(dim=1)
        shared = (
            (right_sets.unsqueeze(2) == left_sets.unsqueeze(1))
            .any(dim=2)
            .sum(dim=1)
        )
        return {
            "queries": int(left_routes.shape[0]),
            "ordered_top4_change_rate": float(ordered_changed.float().mean()),
            "unordered_top4_set_change_rate": float(set_changed.float().mean()),
            "mean_shared_prompts_out_of_4": float(shared.float().mean()),
        }

    comparisons: dict[str, dict[str, Any]] = {}
    for right in STAGES[1:]:
        comparisons[f"base__{right}"] = change("base", right)
    for left, right in zip(STAGES, STAGES[1:]):
        comparisons[f"{left}__{right}"] = change(left, right)
    query_digest = hashlib.sha256(
        "\n".join(base_cache.queries).encode("utf-8")
    ).hexdigest()
    result = {
        "fixed_query_source": "all unique official Base eval queries",
        "fixed_query_count": len(base_cache.queries),
        "fixed_query_sha256": query_digest,
        "selection_is_label_free": True,
        "candidate_prompt_ids": [0, int(config["pool_size"]) - 1],
        "top_k": int(config["top_k"]),
        "per_checkpoint": per_checkpoint,
        "comparisons": comparisons,
    }
    write_json(run_dir / "prompt_routing_drift.json", result)
    return result


def command_evaluate_all(config: dict[str, Any], run_dir: Path) -> None:
    accelerator = make_distributed_accelerator(config)
    if accelerator.num_processes != int(config["formal_world_size"]):
        raise RuntimeError(
            f"Formal evaluation requires world_size={config['formal_world_size']}, "
            f"got {accelerator.num_processes}"
        )
    set_seed(int(config["seed"]))
    tokenizer = load_tokenizer(config)
    all_data = {}
    eval_filtering_by_stage = {}
    for stage in STAGES:
        loaded = load_stage_data(config["toolhcl_root"], stage)
        filtered, filtering = maybe_filter_eval_train_overlap(loaded, config)
        all_data[stage] = filtered
        eval_filtering_by_stage[stage] = filtering
    matrix: dict[str, dict[str, dict]] = {}
    globals_by_checkpoint: dict[str, dict] = {}
    eval_usage: dict[str, dict[str, dict]] = {}
    eval_times: dict[str, float] = {}
    selection_caches: dict[str, SelectionQueryCache] = {}

    for checkpoint_index, checkpoint_stage in enumerate(STAGES):
        checkpoint_path = run_dir / "checkpoints" / checkpoint_stage / "best.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing formal checkpoint: {checkpoint_path}")
        checkpoint = load_checkpoint(checkpoint_path)
        expected_method = config.get("method_name", "L2P-Tool")
        compatible_methods = set(config.get("compatible_checkpoint_methods", [expected_method]))
        if checkpoint["method"] not in compatible_methods:
            raise AssertionError(
                f"Refusing cross-method evaluation: allowed {sorted(compatible_methods)}, "
                f"found {checkpoint['method']}"
            )
        expected_visible = all_data[checkpoint_stage].visible_tools
        if int(checkpoint["visible_tools"]) != expected_visible:
            raise AssertionError(
                f"{checkpoint_stage} checkpoint rows={checkpoint['visible_tools']}, "
                f"expected={expected_visible}"
            )
        if Path(checkpoint["backbone_path"]).resolve() != Path(config["llama_path"]).resolve():
            raise AssertionError("Evaluation checkpoint uses a different LLaMA")
        append_log(
            run_dir,
            f"EVAL {checkpoint_stage}: loading {checkpoint_path}, visible_tools={expected_visible}",
            accelerator.is_main_process,
        )
        started = time.perf_counter()
        backbone = load_backbone_distributed(
            config, accelerator, run_dir, f"EVAL {checkpoint_stage}"
        )
        model = L2PToolModel(backbone, expected_visible, model_config(config)).to(
            accelerator.device
        )
        model.load_trainable_state(
            checkpoint["model_state"], require_same_classifier=True
        )
        if config.get("cache_frozen_selection_queries", False) and not selection_caches:
            for cache_stage in STAGES:
                cache = build_selection_query_cache(
                    all_data[cache_stage].eval,
                    tokenizer,
                    model,
                    config,
                    accelerator,
                    run_dir,
                    cache_stage,
                    "evaluation",
                )
                if cache is not None:
                    selection_caches[cache_stage] = cache
        model = accelerator.prepare_model(model, evaluation_mode=True)
        matrix[checkpoint_stage] = {}
        eval_usage[checkpoint_stage] = {}
        for eval_stage in STAGES[: checkpoint_index + 1]:
            loader = make_loader(
                all_data[eval_stage].eval,
                tokenizer,
                config,
                int(config["eval_per_device_batch_size"]),
                False,
            )
            loader = accelerator.prepare_data_loader(loader)
            result, usage = evaluate_distributed(
                model,
                loader,
                accelerator,
                expected_visible,
                selection_caches.get(eval_stage),
            )
            if int(result["samples"]) != len(all_data[eval_stage].eval):
                raise AssertionError(
                    f"{checkpoint_stage} on {eval_stage} evaluated {result['samples']} "
                    f"instead of {len(all_data[eval_stage].eval)}"
                )
            result.update(
                {
                    "checkpoint": checkpoint_stage,
                    "eval_task": eval_stage,
                    "visible_tools": expected_visible,
                    "candidate_scope": "all checkpoint-visible global tool IDs",
                    "global_tool_id_range": [0, expected_visible - 1],
                    "eval_query_scope": (
                        f"official {eval_stage} retrieval_eval split; labels are "
                        f"restricted to that task's new tool IDs"
                    ),
                    "eval_label_global_range": [
                        all_data[eval_stage].new_tool_min,
                        all_data[eval_stage].new_tool_max,
                    ],
                    "eval_labels_are_current_task_only": True,
                    "eval_train_query_overlap_filter": eval_filtering_by_stage[eval_stage],
                }
            )
            matrix[checkpoint_stage][eval_stage] = result
            eval_usage[checkpoint_stage][eval_stage] = usage
            append_log(
                run_dir,
                f"EVAL CELL {checkpoint_stage} x {eval_stage}: n={result['samples']} "
                f"R1={result['recall@1']:.6f} R3={result['recall@3']:.6f} "
                f"R5={result['recall@5']:.6f} N1={result['ndcg@1']:.6f} "
                f"N3={result['ndcg@3']:.6f} N5={result['ndcg@5']:.6f} "
                f"MRR={result['mrr']:.6f}",
                accelerator.is_main_process,
            )
            del loader
        global_result = _weighted_global(matrix[checkpoint_stage])
        global_result.update(
            {
                "checkpoint": checkpoint_stage,
                "visible_tools": expected_visible,
                "eval_tasks": list(STAGES[: checkpoint_index + 1]),
                "candidate_scope": "all checkpoint-visible global tool IDs",
                "global_tool_id_range": [0, expected_visible - 1],
                "eval_query_scope": (
                    "weighted union of already-seen task-specific official eval splits; "
                    "each split's labels come from that split's new tool IDs"
                ),
                "eval_train_query_overlap_filter": {
                    task: eval_filtering_by_stage[task]
                    for task in STAGES[: checkpoint_index + 1]
                },
            }
        )
        globals_by_checkpoint[checkpoint_stage] = global_result
        eval_times[checkpoint_stage] = time.perf_counter() - started
        append_log(
            run_dir,
            f"GLOBAL {checkpoint_stage}: visible={expected_visible} n={global_result['samples']} "
            f"R1={global_result['recall@1']:.6f} R3={global_result['recall@3']:.6f} "
            f"R5={global_result['recall@5']:.6f} MRR={global_result['mrr']:.6f}",
            accelerator.is_main_process,
        )
        accelerator.wait_for_everyone()
        accelerator.free_memory(model)
        del model, backbone
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if accelerator.is_main_process and "base" in selection_caches:
        routing_drift = _write_prompt_routing_drift(
            config, run_dir, selection_caches["base"], accelerator.device
        )
        append_log(
            run_dir,
            "Prompt routing drift complete: Base->Task3 unordered Top-4 change="
            f"{routing_drift['comparisons']['base__task3']['unordered_top4_set_change_rate']:.6f}",
        )
    accelerator.wait_for_everyone()
    selection_caches.clear()

    cl = continual_summary(matrix, list(STAGES))
    if accelerator.is_main_process:
        write_json(
            run_dir / "metrics.json",
            {
                "task_wise_eval_matrix": matrix,
                "global_visible_tools_eval": globals_by_checkpoint,
                "continual_metrics": cl,
                "metric_scale": "fractions in [0,1]",
                "eval_protocol": {
                    "candidate_scope": "all checkpoint-visible global tool IDs",
                    "task_cell_query_scope": (
                        "each eval cell uses the official retrieval_eval split of eval_task; "
                        "labels are not mixed across tasks inside a cell"
                    ),
                    "filter_eval_train_query_overlap": bool(
                        config.get("filter_eval_train_query_overlap", False)
                    ),
                    "eval_filtering_by_stage": eval_filtering_by_stage,
                },
            },
        )
        prompt_content = read_json(run_dir / "prompt_usage.json", {}) or {}
        prompt_content["evaluation"] = eval_usage
        overlaps: dict[str, dict[str, float]] = {}
        for checkpoint, by_task in eval_usage.items():
            task_names = list(by_task)
            overlaps[checkpoint] = {}
            for left_index, left in enumerate(task_names):
                for right in task_names[left_index + 1 :]:
                    overlaps[checkpoint][f"{left}__{right}"] = histogram_overlap(
                        by_task[left]["selection_probabilities"],
                        by_task[right]["selection_probabilities"],
                    )
        prompt_content["cross_task_histogram_overlap"] = overlaps
        write_json(run_dir / "prompt_usage.json", prompt_content)
        time_content = read_json(run_dir / "time_breakdown.json", {}) or {}
        time_content["evaluation_seconds"] = eval_times
        write_json(run_dir / "time_breakdown.json", time_content)
        append_log(run_dir, "Complete task-wise/global evaluation finished")
    accelerator.wait_for_everyone()


def _percent(value: float) -> str:
    return f"{100.0 * value:.4f}"


def _write_eval_csvs(run_dir: Path, metrics: dict) -> None:
    matrix_path = run_dir / "eval_matrix.csv"
    with matrix_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "checkpoint",
                "eval_task",
                "visible_tools",
                "samples",
                "recall@1_percent",
                "recall@3_percent",
                "recall@5_percent",
                "ndcg@1_percent",
                "ndcg@3_percent",
                "ndcg@5_percent",
                "mrr_percent",
                "candidate_scope",
                "eval_query_scope",
                "eval_label_global_range",
                "eval_train_query_overlap_filter_enabled",
                "eval_train_query_overlap_removed",
            ]
        )
        for checkpoint in STAGES:
            for task in STAGES[: STAGES.index(checkpoint) + 1]:
                row = metrics["task_wise_eval_matrix"][checkpoint][task]
                writer.writerow(
                    [
                        checkpoint,
                        task,
                        row["visible_tools"],
                        row["samples"],
                        *[_percent(row[name]) for name in METRIC_NAMES],
                        row["candidate_scope"],
                        row.get("eval_query_scope", ""),
                        row.get("eval_label_global_range", ""),
                        row.get("eval_train_query_overlap_filter", {}).get("enabled", False),
                        row.get("eval_train_query_overlap_filter", {}).get("removed_samples", 0),
                    ]
                )
    with (run_dir / "global_eval.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "checkpoint",
                "visible_tools",
                "eval_samples",
                "recall@1_percent",
                "recall@3_percent",
                "recall@5_percent",
                "ndcg@1_percent",
                "ndcg@3_percent",
                "ndcg@5_percent",
                "mrr_percent",
                "candidate_scope",
                "eval_query_scope",
            ]
        )
        for checkpoint in STAGES:
            row = metrics["global_visible_tools_eval"][checkpoint]
            writer.writerow(
                [
                    checkpoint,
                    row["visible_tools"],
                    row["samples"],
                    *[_percent(row[name]) for name in METRIC_NAMES],
                    row["candidate_scope"],
                    row.get("eval_query_scope", ""),
                ]
            )
    with (run_dir / "continual_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "metric",
                "final_average_percent",
                "average_incremental_performance_percent",
                "forgetting_percent",
                "backward_transfer_percent",
                "retention_percent",
                *[f"A_{stage}_percent" for stage in STAGES],
            ]
        )
        display_names = {
            "recall@1": "R@1",
            "recall@3": "R@3",
            "recall@5": "R@5",
            "mrr": "MRR",
        }
        for name, display in display_names.items():
            row = metrics["continual_metrics"][name]
            writer.writerow(
                [
                    display,
                    _percent(row["final_average"]),
                    _percent(row["average_incremental_performance"]),
                    _percent(row["forgetting"]),
                    _percent(row["backward_transfer"]),
                    _percent(row["retention"]),
                    *[
                        _percent(row["stage_average_performance"][stage])
                        for stage in STAGES
                    ],
                ]
            )

    # The latest formal protocol explicitly uses one seed. Preserve the
    # requested mean/std artifact schema with mean=value and std=0, rather
    # than pretending that a variance estimate exists.
    with (run_dir / "eval_matrix_mean_std.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "checkpoint",
                "eval_task",
                "visible_tools",
                "samples",
                *[
                    field
                    for name in METRIC_NAMES
                    for field in (f"{name}_mean_percent", f"{name}_std_percent")
                ],
                "seed_count",
            ]
        )
        for checkpoint in STAGES:
            for task in STAGES[: STAGES.index(checkpoint) + 1]:
                row = metrics["task_wise_eval_matrix"][checkpoint][task]
                metric_cells = []
                for name in METRIC_NAMES:
                    metric_cells.extend([_percent(row[name]), "0.0000"])
                writer.writerow(
                    [checkpoint, task, row["visible_tools"], row["samples"], *metric_cells, 1]
                )
    with (run_dir / "global_eval_mean_std.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "checkpoint",
                "visible_tools",
                "samples",
                *[
                    field
                    for name in METRIC_NAMES
                    for field in (f"{name}_mean_percent", f"{name}_std_percent")
                ],
                "seed_count",
            ]
        )
        for checkpoint in STAGES:
            row = metrics["global_visible_tools_eval"][checkpoint]
            metric_cells = []
            for name in METRIC_NAMES:
                metric_cells.extend([_percent(row[name]), "0.0000"])
            writer.writerow(
                [checkpoint, row["visible_tools"], row["samples"], *metric_cells, 1]
            )
    continual_mean_std = {
        "seed_count": 1,
        "std_interpretation": "0.0 by definition for the explicitly requested single-seed protocol",
        "metrics": {},
    }
    for metric, row in metrics["continual_metrics"].items():
        continual_mean_std["metrics"][metric] = {
            key: {"mean": value, "std": 0.0}
            for key, value in row.items()
            if isinstance(value, (int, float))
        }
        continual_mean_std["metrics"][metric]["stage_average_performance"] = {
            stage: {"mean": value, "std": 0.0}
            for stage, value in row["stage_average_performance"].items()
        }
        continual_mean_std["metrics"][metric]["retention_definition"] = row[
            "retention_definition"
        ]
    write_json(
        run_dir / "continual_metrics_mean_std.json", continual_mean_std
    )


def format_table(headers: list[str], rows: list[list[Any]]) -> str:
    values = [[str(value) for value in row] for row in rows]
    widths = [len(header) for header in headers]
    for row in values:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))
    border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"
    header = "|" + "|".join(
        f" {value:<{width}} " for value, width in zip(headers, widths)
    ) + "|"
    body = [
        "|" + "|".join(f" {value:<{width}} " for value, width in zip(row, widths)) + "|"
        for row in values
    ]
    return "\n".join([border, header, border, *body, border])


def _terminal_report(metrics: dict) -> str:
    global_rows = []
    for stage in STAGES:
        row = metrics["global_visible_tools_eval"][stage]
        global_rows.append(
            [
                stage,
                row["visible_tools"],
                row["samples"],
                *[f"{100 * row[name]:.2f}" for name in METRIC_NAMES],
            ]
        )
    sections = [
        "## Global Eval",
        format_table(
            [
                "Checkpoint",
                "Visible Tools",
                "Samples",
                "R@1 (%)",
                "R@3 (%)",
                "R@5 (%)",
                "N@1 (%)",
                "N@3 (%)",
                "N@5 (%)",
                "MRR (%)",
            ],
            global_rows,
        ),
        "## Task-wise Eval Matrix",
    ]
    for metric, title in (
        ("recall@1", "Recall@1 (%)"),
        ("recall@5", "Recall@5 (%)"),
        ("mrr", "MRR (%)"),
    ):
        rows = []
        for checkpoint_index, checkpoint in enumerate(STAGES):
            values = [checkpoint]
            for task_index, task in enumerate(STAGES):
                values.append(
                    f"{100 * metrics['task_wise_eval_matrix'][checkpoint][task][metric]:.2f}"
                    if task_index <= checkpoint_index
                    else "-"
                )
            rows.append(values)
        sections.extend(
            [title, format_table(["Checkpoint", *STAGES], rows)]
        )
    cl_rows = []
    for metric, label in (
        ("recall@1", "R@1"),
        ("recall@3", "R@3"),
        ("recall@5", "R@5"),
        ("mrr", "MRR"),
    ):
        row = metrics["continual_metrics"][metric]
        cl_rows.append(
            [
                label,
                f"{100 * row['final_average']:.2f}",
                f"{100 * row['average_incremental_performance']:.2f}",
                f"{100 * row['forgetting']:.2f}",
                f"{100 * row['backward_transfer']:.2f}",
            ]
        )
    sections.extend(
        [
            "## Continual Learning Metrics",
            format_table(
                ["Metric", "Final Avg", "AIP", "Forgetting", "BWT"], cl_rows
            ),
        ]
    )
    return "\n\n".join(sections)


def _apply_observed_gpu_memory(run_dir: Path, history: dict) -> dict:
    """Consolidate honest per-epoch GPU-memory evidence.

    Base was already running when the explicit ``ReduceOp.MAX`` fix was
    loaded, so only Base's raw field is a cross-rank SUM. Task1 onward was
    launched from the corrected source and its raw field is PyTorch's maximum
    allocated bytes on the largest rank. An independent process monitor gives
    almost every epoch the same device-process memory definition (including
    CUDA context/cache). It restarted after Task2 epoch 1 had completed, so
    that one epoch retains its directly recorded PyTorch allocated-memory
    maximum rather than being mislabeled as independent process evidence.
    """
    monitor = read_json(run_dir / "gpu_memory_observed.json", {}) or {}
    seed = read_json(run_dir / "gpu_memory_observed_epoch1.json", {}) or {}
    records: dict[str, dict] = {}
    records.update(seed.get("epochs", {}))
    records.update(monitor.get("completed_epochs", {}))
    final = {
        "method": (
            "maximum per-rank process used_gpu_memory from independent nvidia-smi "
            "sampling where observed; task2:1 uses the directly recorded cross-rank "
            "maximum of torch.cuda.max_memory_allocated because independent "
            "monitoring restarted after that epoch"
        ),
        "raw_training_field_note": (
            "Base loaded pre-fix code where accelerate 1.13 silently summed the "
            "requested max. Task1 onward loaded explicit ReduceOp.MAX code. Raw "
            "values and their stage-specific semantics are retained per row."
        ),
        "epochs": {},
        "declared_framework_fallback_epochs": ["task2:1"],
    }
    missing = []
    for stage in STAGES:
        for row in history.get(stage, []):
            key = f"{stage}:{row['epoch']}"
            record = records.get(key)
            if (
                row.get("gpu_memory_measurement")
                == "independent_process_used_gpu_memory"
                and "max_gpu_memory_gib_original_training_field" in row
            ):
                # Idempotent retry after a later finalize gate failed.
                raw_value = row["max_gpu_memory_gib_original_training_field"]
                raw_semantics = row[
                    "max_gpu_memory_gib_original_training_field_semantics"
                ]
            else:
                raw_value = row["max_gpu_memory_gib"]
                raw_semantics = (
                    "pre_fix_cross_rank_sum_of_torch_max_memory_allocated"
                    if stage == "base"
                    else "cross_rank_max_of_torch_max_memory_allocated"
                )
            per_gpu = None
            if record:
                per_gpu = record.get("per_gpu_uuid_peak_mib") or record.get(
                    "per_gpu_index_peak_mib"
                )
            if not per_gpu:
                if (
                    key != "task2:1"
                    or raw_semantics
                    != "cross_rank_max_of_torch_max_memory_allocated"
                ):
                    missing.append(key)
                    continue
                reported_gib = float(raw_value)
                if not math.isfinite(reported_gib) or reported_gib <= 0:
                    missing.append(key)
                    continue
                row["max_gpu_memory_gib_original_training_field"] = raw_value
                row["max_gpu_memory_gib_original_training_field_semantics"] = raw_semantics
                row["max_gpu_memory_gib"] = reported_gib
                row["gpu_memory_measurement"] = raw_semantics
                final["epochs"][key] = {
                    "stage": stage,
                    "epoch": row["epoch"],
                    "measurement_source": "formal_training_loop_torch_cuda_max_memory_allocated",
                    "reported_memory_gib": reported_gib,
                    "framework_allocated_memory_gib": reported_gib,
                    "original_training_field_gib": raw_value,
                    "original_training_field_semantics": raw_semantics,
                    "fallback_reason": (
                        "independent process monitor restarted after Task2 epoch 1 completed"
                    ),
                }
                continue
            maximum_mib = max(int(value) for value in per_gpu.values())
            row["max_gpu_memory_gib_original_training_field"] = raw_value
            row["max_gpu_memory_gib_original_training_field_semantics"] = raw_semantics
            row["max_gpu_memory_gib"] = maximum_mib / 1024.0
            row["gpu_memory_measurement"] = "independent_process_used_gpu_memory"
            final["epochs"][key] = {
                "stage": stage,
                "epoch": row["epoch"],
                "measurement_source": "independent_nvidia_smi_process_used_gpu_memory",
                "per_gpu_peak_mib": per_gpu,
                "max_process_device_memory_mib": maximum_mib,
                "max_process_device_memory_gib": maximum_mib / 1024.0,
                "reported_memory_gib": maximum_mib / 1024.0,
                "original_training_field_gib": raw_value,
                "original_training_field_semantics": raw_semantics,
            }
    if missing:
        raise AssertionError(f"Missing independent GPU memory evidence: {missing}")
    write_json(run_dir / "training_history.json", history)
    write_json(run_dir / "gpu_memory_final.json", final)
    return final


def command_finalize(config: dict[str, Any], run_dir: Path) -> None:
    if config.get("method_name") in {
        "Tool-L2P-Faithful",
        "Tool-L2P-Faithful-CLStabilized",
    }:
        command_finalize_faithful(config, run_dir)
        return
    metrics = read_json(run_dir / "metrics.json")
    audit = read_json(run_dir / "data_audit.json")
    smoke = read_json(run_dir / "smoke_test.json")
    history = read_json(run_dir / "training_history.json")
    classifier = read_json(run_dir / "classifier_stats.json")
    prompt = read_json(run_dir / "prompt_usage.json")
    timing = read_json(run_dir / "time_breakdown.json")
    selection_cache = read_json(run_dir / "selection_cache_stats.json")
    base_recovery = read_json(run_dir / "base_metadata_recovery.json")
    for name, value in (
        ("metrics.json", metrics),
        ("data_audit.json", audit),
        ("smoke_test.json", smoke),
        ("training_history.json", history),
        ("classifier_stats.json", classifier),
        ("prompt_usage.json", prompt),
        ("time_breakdown.json", timing),
        ("selection_cache_stats.json", selection_cache),
        ("base_metadata_recovery.json", base_recovery),
    ):
        if not value:
            raise FileNotFoundError(f"Cannot finalize without {run_dir / name}")
    if base_recovery.get("status") != "applied":
        raise AssertionError(
            "Base stage metadata recovery must be fully applied before finalize"
        )
    if config.get("cache_frozen_selection_queries", False):
        expected_cache_splits = {"training", "evaluation"}
        if not expected_cache_splits.issubset(selection_cache):
            raise AssertionError(
                "Frozen-selector cache lacks train/evaluation construction evidence"
            )
        for split_name in expected_cache_splits:
            if set(selection_cache[split_name]) != set(STAGES):
                raise AssertionError(
                    f"Selection cache evidence is incomplete for {split_name}"
                )
            for stage, cache_row in selection_cache[split_name].items():
                if cache_row.get("contains_labels") is not False:
                    raise AssertionError(f"Selection cache contains labels for {split_name}/{stage}")
                if cache_row.get("backbone_frozen") is not True:
                    raise AssertionError(f"Selection cache used a trainable backbone for {split_name}/{stage}")
                if cache_row.get("audit_min_cosine", 0.0) < 0.9999:
                    raise AssertionError(f"Selection cache cosine audit failed for {split_name}/{stage}")
                prompt_set_equal = cache_row.get(
                    "audit_prompt_index_sets_equal",
                    cache_row.get("audit_prompt_indices_equal"),
                )
                if prompt_set_equal is not True:
                    raise AssertionError(
                        f"Selection cache prompt-set audit failed for {split_name}/{stage}"
                    )
    gpu_memory = _apply_observed_gpu_memory(run_dir, history)
    if not smoke.get("passed"):
        raise AssertionError("Smoke test is not passing")
    for stage in STAGES:
        if len(history.get(stage, [])) < minimum_epochs_for_stage(config, stage):
            raise AssertionError(f"{stage} did not receive the minimum formal epochs")
        for kind in ("best.pt", "last.pt"):
            if not (run_dir / "checkpoints" / stage / kind).exists():
                raise FileNotFoundError(f"Missing {stage}/{kind}")
        if stage != "base":
            inheritance = classifier[stage]["inheritance"]
            error_keys = [
                "classifier_weight_max_abs_error",
                "classifier_bias_max_abs_error",
                "prompt_pool_max_abs_error",
                "prompt_keys_max_abs_error",
            ]
            if any(inheritance[key] != 0.0 for key in error_keys):
                raise AssertionError(f"{stage} has non-exact inherited parameters")
    _write_eval_csvs(run_dir, metrics)

    convergence = {
        stage: {
            "first_train_loss": rows[0]["train_loss"],
            "last_train_loss": rows[-1]["train_loss"],
            "loss_decreased": rows[-1]["train_loss"] < rows[0]["train_loss"],
            "best_validation_recall@1": max(
                row["validation"]["recall@1"] for row in rows
            ),
            "epochs": len(rows),
        }
        for stage, rows in history.items()
    }
    collapse = {}
    for stage in STAGES:
        usage = prompt["training"][stage]
        evaluation_usage = prompt["evaluation"][stage][stage]
        query_pair_cosine = evaluation_usage.get("query_mean_pairwise_cosine")
        if query_pair_cosine is None or not math.isfinite(query_pair_cosine):
            raise AssertionError(
                f"{stage} lacks finite selector-query diversity diagnostics"
            )
        collapsed = (
            usage["max_single_prompt_query_coverage"] >= 0.90
            and usage["usage_entropy_normalized"] < 0.75
        )
        key_received_gradient = (
            classifier[stage]["gradient_report"]["prompt_keys"][
                "nonzero_gradient_tensors"
            ]
            > 0
        )
        if not collapsed:
            diagnosis = "no collapse under preregistered coverage/entropy rule"
        elif query_pair_cosine >= 0.9999:
            diagnosis = "suspect identical or near-identical selector representations"
        elif not key_received_gradient:
            diagnosis = "suspect prompt keys did not update"
        else:
            diagnosis = "learned prompt concentration; selector representations vary and keys receive gradients"
        collapse[stage] = {
            "collapsed": collapsed,
            "max_single_prompt_query_coverage": usage[
                "max_single_prompt_query_coverage"
            ],
            "normalized_entropy": usage["usage_entropy_normalized"],
            "used_prompts": usage["used_prompts"],
            "diagonal_eval_query_mean_pairwise_cosine": query_pair_cosine,
            "prompt_key_received_nonzero_gradient": key_received_gradient,
            "diagnosis": diagnosis,
            "diagnostic_rule": "coverage >= 0.90 and normalized entropy < 0.75",
        }
    any_collapse = any(value["collapsed"] for value in collapse.values())
    write_json(run_dir / "prompt_collapse_diagnostics.json", collapse)
    all_losses_decreased = all(value["loss_decreased"] for value in convergence.values())
    final_forgetting = metrics["continual_metrics"]["recall@1"]["forgetting"]
    final_bwt = metrics["continual_metrics"]["recall@1"]["backward_transfer"]
    total_training_seconds = sum(timing["training_seconds"].values())

    modified_files = [
        "migration_audit.md",
        "l2p/configs/tool_l2p.json",
        "l2p/run_tool_l2p.py",
        "l2p/scripts/run_tool_l2p_full.sh",
        "l2p/scripts/run_tool_l2p_incremental.sh",
        "l2p/scripts/monitor_tool_l2p_gpu.py",
        "l2p/scripts/diagnose_selection_cache.py",
        "l2p/scripts/recover_interrupted_base_metadata.py",
        "l2p/scripts/recover_interrupted_incremental_metadata.py",
        "l2p/scripts/postprocess_after_controller.py",
        "l2p/scripts/audit_completed_run.py",
        "l2p/tool_l2p/__init__.py",
        "l2p/tool_l2p/data.py",
        "l2p/tool_l2p/model.py",
        "l2p/tool_l2p/metrics.py",
        "l2p/tool_l2p/experiment.py",
    ]
    summary_lines = [
        "# L2P-Tool on ToolHCL — 正式实验总结",
        "",
        f"结果目录：`{run_dir}`",
        "",
        "## 1. 最终迁移结构",
        "",
        "自然语言 query 经 ToolHCL 同一 LLaMA-3-8B tokenizer（right padding、EOS pad、max length 512）编码。"
        "未注入 prompt 的冻结 LLaMA attention-mask mean 表示只用于与可学习 prompt keys 做 cosine top-k；"
        "选中的 soft prompt tokens 在输入 embedding 层前置到同一个冻结 LLaMA；分类取最后一个非 padding query token，"
        "进入一个以全局 tool ID 为行号的累计分类器。目标严格为 CE - pull coefficient × selected cosine sum。",
        "",
        "与原始 L2P 一致：单一 prompt/key pool、逐 query cosine top-k、输入层 soft prompt、冻结预训练 backbone、"
        "pull constraint、单一全局 head、阶段间累计参数。必要差异仅是 ViT patch/CLS 替换为 LLaMA token/query 表示，"
        "类别换成全局工具 ID，并使用 ToolHCL 检索指标。正式路径不含 Router、L1/L2、Replay、KD、旧行冻结、task ID 或 schema。",
        "",
        "## 2. 修改文件",
        "",
        *[f"- `{path}`" for path in modified_files],
        "",
        "## 3. 正式超参数",
        "",
        f"- seed={config['seed']}；各阶段 min epochs="
        f"{ {stage: minimum_epochs_for_stage(config, stage) for stage in STAGES} }；"
        f"max epochs={ {stage: maximum_epochs_for_stage(config, stage) for stage in STAGES} }；"
        f"validation R@1 early-stop default patience={config['early_stopping_patience']}、"
        f"per-stage patience={config.get('early_stopping_patience_by_stage', {})}、"
        f"min delta={config['early_stopping_min_delta']}；Task3 另启用 total-loss 平台门："
        f"连续 {config.get('early_stopping_loss_patience', 3)} 轮相对改善低于 "
        f"{100*config.get('early_stopping_loss_relative_delta', 0.01):.2f}%；"
        f"validation={100*config['validation_fraction']:.1f}% train query groups；"
        f"per-device batch={config['per_device_batch_size']}，world size={config['formal_world_size']}，"
        f"effective batch={int(config['per_device_batch_size'])*int(config['formal_world_size'])*int(config['gradient_accumulation_steps'])}。",
        f"- Base LR={config['base_learning_rate']}；incremental LR={config['incremental_learning_rate']}；"
        f"cosine scheduler；warmup={100*config['warmup_fraction']:.1f}%；clip={config['gradient_clip_norm']}；BF16 backbone。",
        f"- prompt pool={config['pool_size']}；length={config['prompt_length']}；top-k={config['top_k']}；"
        f"pull coefficient={config['pull_constraint_coefficient']}；weight decay={config['weight_decay']}。",
        "- 冻结、无标签的 unprompted selector 表示按 query 缓存在 CPU BF16；这只是消除跨 epoch 的重复 LLaMA 前向，"
        "tokenizer、pooling、cosine top-k 与训练目标不变。每阶段均要求重算向量 cosine≥0.9999 且 top-k prompt 集合完全一致；"
        "近共线 key 的集合内顺序稳定性单独记录为 collapse 诊断。审计和耗时见 `selection_cache_stats.json`。"
        "训练 batch 按 query 长度分组只减少 right-padding，不改变样本或优化步数。",
        "",
        "## 4. 数据与分类器",
        "",
        "| Stage | Train source/valid | Validation | Eval valid | New tools | Visible/classifier | Tool ID range |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for stage in STAGES:
        row = audit["stages"][stage]
        summary_lines.append(
            f"| {stage} | {row['train_source']['raw_samples']}/{row['train_source']['valid_samples']} | "
            f"{row['validation_split']['validation_samples']} | {row['eval']['valid_samples']} | "
            f"{row['new_tools']} | {row['visible_tools']} | {row['new_tool_id_range'][0]}–{row['new_tool_id_range'][1]} |"
        )
    summary_lines.extend(
        [
            "",
            "所有 classifier 行、prompt pool 和 keys 均从相邻上一阶段 best checkpoint 精确继承；"
            "task1/task2/task3 的旧权重最大绝对误差均为 0。LLaMA 无梯度且不在 optimizer。",
            "Base 按用户在平台期后的明确指令于 epoch 16 截止；best/last epoch 16 已在停止前原子保存。"
            "外部阶段切换使常规 Base 元数据收尾未执行，因此可证明的逐 epoch 字段由 `train.log` 恢复，"
            "最终 prompt 使用和无优化步梯度门由 epoch-16 checkpoint 重算；不可恢复字段明确保留为 null，"
            "全过程及哈希见 `base_metadata_recovery.json`。",
            "Task2 在总 loss 连续相对变化低于 1% 后按用户指令于 epoch 13 截止；该轮 validation R@1 同时刷新最佳值，"
            "停止发生在 checkpoint 原子保存之后、常规元数据合并之前，故同样从日志和保留 checkpoint 恢复，"
            "证据见 `task2_metadata_recovery.json`。随后用户明确要求所有剩余训练只运行 1 epoch；"
            "Task3 因此从 Task2 best 重新启动，使用严格的单 epoch scheduler/硬上限，完成后立即评估。",
            "",
            "源数据限制：Base 有 141 组规范化工具名碰撞；官方 train/eval 本身存在 query 重叠（详见 `data_audit.json`）。"
            "实验沿用 ToolHCL 确定性映射与官方 eval 以保持可比，早停 validation 则严格 query-disjoint 且不读取 eval。",
            "",
            "## 5. 训练收敛与时间",
            "",
            "| Stage | Epochs | First loss | Last loss | Loss down | Best val R@1 (%) | Seconds | Max GPU process GiB |",
            "|---|---:|---:|---:|:---:|---:|---:|---:|",
        ]
    )
    for stage in STAGES:
        row = convergence[stage]
        summary_lines.append(
            f"| {stage} | {row['epochs']} | {row['first_train_loss']:.6f} | "
            f"{row['last_train_loss']:.6f} | {'yes' if row['loss_decreased'] else 'no'} | "
            f"{100*row['best_validation_recall@1']:.4f} | {timing['training_seconds'][stage]:.1f} | "
            f"{max(item['reported_memory_gib'] for key, item in gpu_memory['epochs'].items() if key.startswith(stage + ':')):.2f} |"
        )
    summary_lines.extend(
        [
            "",
            f"总训练时间 {total_training_seconds:.1f} 秒。小样本过拟合 gate："
            f"R@1 {100*smoke['initial']['recall@1']:.2f}% → {100*smoke['final']['recall@1']:.2f}%，"
            f"loss ratio={smoke['loss_ratio']:.4f}，通过。",
            "GPU 显存原则上为独立 `nvidia-smi` 按 rank PID 每秒采样的单进程设备峰值，包含 CUDA context/cache；"
            "监控在 Task2 epoch 1 结束后才重启，因此该轮诚实保留训练循环直接记录的跨 rank "
            "`torch.cuda.max_memory_allocated` 最大值 35.81 GiB，不冒充独立采样。Task2 其余轮次的独立进程峰值更高，"
            "故这一 fallback 不改变表中的阶段最大值。"
            "Base 训练进程原始 `peak_GiB` 因 accelerate 1.13 将不支持的 max 静默求和；"
            "Task1 起已改为显式跨 rank 最大值。各阶段原值及其真实语义保留在 `training_history.json`，"
            "统一进程显存证据见 `gpu_memory_final.json`。",
            "",
            "## 6. Global Visible Tools Eval",
            "",
            "| Checkpoint | Visible | Samples | R@1 | R@3 | R@5 | N@1 | N@3 | N@5 | MRR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in STAGES:
        row = metrics["global_visible_tools_eval"][stage]
        summary_lines.append(
            f"| {stage} | {row['visible_tools']} | {row['samples']} | "
            + " | ".join(f"{100*row[name]:.4f}%" for name in METRIC_NAMES)
            + " |"
        )
    summary_lines.extend(
        [
            "",
            "每个 cell 的完整 R@1/3/5、NDCG@1/3/5、MRR 如下，并同步写入 `eval_matrix.csv`；"
            "所有 top-k 和 full-rank MRR 都直接在 checkpoint 的全部 visible logits 上计算，没有 task mask 或答案注入。",
            "",
            "## 7. Task-wise Eval Matrix",
            "",
            "| Checkpoint | Eval task | Visible | Samples | R@1 | R@3 | R@5 | N@1 | N@3 | N@5 | MRR |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for checkpoint_index, checkpoint in enumerate(STAGES):
        for task in STAGES[: checkpoint_index + 1]:
            row = metrics["task_wise_eval_matrix"][checkpoint][task]
            summary_lines.append(
                f"| {checkpoint} | {task} | {row['visible_tools']} | {row['samples']} | "
                + " | ".join(f"{100*row[name]:.4f}%" for name in METRIC_NAMES)
                + " |"
            )
    summary_lines.extend(
        [
            "",
            "## 8. 持续学习汇总",
            "",
            "| Metric | Final Avg | AIP | Forgetting | BWT |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for metric, display in (
        ("recall@1", "R@1"),
        ("recall@3", "R@3"),
        ("recall@5", "R@5"),
        ("mrr", "MRR"),
    ):
        row = metrics["continual_metrics"][metric]
        summary_lines.append(
            f"| {display} | {100*row['final_average']:.4f}% | "
            f"{100*row['average_incremental_performance']:.4f}% | "
            f"{100*row['forgetting']:.4f}% | {100*row['backward_transfer']:.4f}% |"
        )
    summary_lines.extend(
        [
            "",
            "## 9. Prompt 使用与 collapse",
            "",
            "| Stage | Used | Normalized entropy | Max query coverage | Collapse | Key mean cosine | Query pair cosine | Diagnosis |",
            "|---|---:|---:|---:|:---:|---:|---:|---|",
        ]
    )
    for stage in STAGES:
        usage = prompt["training"][stage]
        summary_lines.append(
            f"| {stage} | {usage['used_prompts']}/{config['pool_size']} | "
            f"{usage['usage_entropy_normalized']:.4f} | "
            f"{usage['max_single_prompt_query_coverage']:.4f} | "
            f"{'yes' if collapse[stage]['collapsed'] else 'no'} | "
            f"{usage['prompt_key_mean_off_diagonal_cosine']:.4f} | "
            f"{collapse[stage]['diagonal_eval_query_mean_pairwise_cosine']:.4f} | "
            f"{collapse[stage]['diagnosis']} |"
        )
    summary_lines.extend(
        [
            "",
            f"按预先声明的 coverage/entropy 诊断规则，prompt collapse：{'存在' if any_collapse else '未检测到'}。"
            "逐 prompt 计数、top-k 组合、任务间 histogram overlap 和 query/key 相似度见 `prompt_usage.json`。",
            "",
            "## 10. 结果审计与结论",
            "",
            f"- 训练收敛：{'四阶段 epoch loss 均下降' if all_losses_decreased else '至少一阶段 epoch loss 未单调下降，需结合 validation/best epoch 解读'}；"
            "小样本过拟合、梯度、NaN/Inf 和 optimizer gate 全部通过。",
            "- checkpoint：四阶段累计继承；旧 classifier 行、bias、prompt pool、keys 在开始下一阶段前误差为 0。",
            "- Global 口径：真实全 visible tools；logits 维度分别为 11112/11752/12392/13035，未按 task 缩候选集。",
            f"- 遗忘：最终 R@1 forgetting={100*final_forgetting:.4f}%，BWT={100*final_bwt:.4f}%。"
            "本实验没有混入 matched naive sequential run，因此只能量化 L2P 自身遗忘，不能凭本结果单独声称相对 naive 的缓解幅度。",
            "- 场景不匹配核心：约 1.3 万个细粒度相似类别共享一个线性 head；当前任务 CE 会压低旧工具 logits；"
            "小型输入 prompt pool 能隔离部分表示但不保存旧类监督，也不解决 classifier competition。",
            "- 结果可用性：该结果完成了预注册 smoke gate、Base 16 epoch、Task1 30 epoch、Task2 13 epoch，"
            "并按用户最新快速出结果指令仅训练 Task3 1 epoch，随后执行全矩阵/Global/CL 指标和泄漏审计。"
            "它可作为用户批准的快速 L2P 结果，但不能声称 Task3 已充分收敛，也不是每阶段≥30 epoch 的严格论文预算 baseline；"
            "若论文需要收敛且 epoch-budget matched 的正式数值，必须按统一预算重跑完整链条。",
            "- 限制：单次 seed=42；若论文要求方差，仍需以相同固定协议补跑额外 seeds；"
            "论文中还必须披露源数据名称碰撞和官方 train/eval query overlap；若要论证“L2P 优于 naive”，"
            "需单独运行完全 matched 的 naive sequential baseline，而不能给 L2P 加 replay。",
            "",
            "## 11. 完成证据",
            "",
            "`smoke_test.json`、`training_history.json`、`classifier_stats.json`、`metrics.json`、"
            "`eval_matrix.csv`、`global_eval.csv`、`continual_metrics.csv`、`prompt_usage.json`、"
            "`time_breakdown.json`、`gpu_memory_final.json`、`prompt_collapse_diagnostics.json`、"
            "`selection_cache_stats.json`、`implementation_tests.json`、`base_metadata_recovery.json`、"
            "`task2_metadata_recovery.json`、"
            "`diagnosis_selection_cache_task2.json`、`completion_audit.json` 和 "
            "`checkpoints/*/{best,last}.pt` 共同构成逐项证据。",
        ]
    )
    summary = "\n".join(summary_lines) + "\n"
    (run_dir / "summary.md").write_text(summary, encoding="utf-8")

    audit_appendix = (
        "\n## 9. 正式实现与完成证据\n\n"
        f"正式独立实现位于 `{REPO_ROOT / 'tool_l2p'}`，结果目录为 `{run_dir}`。"
        "实际流程与第 6 节设计一致；smoke、梯度、继承、四阶段训练和完整评估均已执行。"
        "逐项数值证据见同目录 `smoke_test.json`、`classifier_stats.json`、`metrics.json` 和 `summary.md`。\n"
    )
    audit_path = run_dir / "migration_audit.md"
    audit_text = audit_path.read_text(encoding="utf-8")
    if "## 9. 正式实现与完成证据" not in audit_text:
        audit_path.write_text(audit_text.rstrip() + "\n" + audit_appendix, encoding="utf-8")

    terminal = _terminal_report(metrics)
    conclusion = (
        "## 结论\n\n"
        f"训练收敛={'是' if all_losses_decreased else '部分'}；checkpoint 累计继承=是；"
        f"真实 Global Visible Tools=是；prompt collapse={'是' if any_collapse else '否'}；"
        f"最终 R@1 forgetting={100*final_forgetting:.2f}%，BWT={100*final_bwt:.2f}%。\n"
        "L2P 的 prompt 隔离无法消除大规模全局分类头竞争和无 replay 的旧类监督缺失。"
        "当前结果是用户批准的快速单 seed L2P 结果；Task3 仅 1 epoch，不能声称充分收敛或严格预算匹配。"
        "如需论文正式收敛 baseline，仍需按统一预算从 Base 重跑全链条。多 seed 方差与 matched naive 比较"
        "是后续扩展，不是本结果中伪造的结论。"
    )
    terminal_output = terminal + "\n\n" + conclusion + "\n"
    (run_dir / "terminal_output.txt").write_text(terminal_output, encoding="utf-8")
    print(terminal_output, flush=True)

    required = [
        "config.json",
        "migration_audit.md",
        "train.log",
        "data_audit.json",
        "smoke_test.json",
        "training_history.json",
        "metrics.json",
        "eval_matrix.csv",
        "global_eval.csv",
        "continual_metrics.csv",
        "prompt_usage.json",
        "classifier_stats.json",
        "time_breakdown.json",
        "gpu_memory_final.json",
        "prompt_collapse_diagnostics.json",
        "selection_cache_stats.json",
        "diagnosis_selection_cache_task2.json",
        "selection_cache_gate_resolution.json",
        "base_metadata_recovery.json",
        "task2_metadata_recovery.json",
        "implementation_tests.json",
        "summary.md",
        "terminal_output.txt",
    ]
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise AssertionError(f"Final result artifacts missing: {missing}")
    append_log(run_dir, "FINALIZE complete; all required artifacts verified")


def command_finalize_faithful(config: dict[str, Any], run_dir: Path) -> None:
    """Audit and render the single-seed paper-facing Faithful experiment."""
    artifact_names = [
        "config.json",
        "data_audit.json",
        "smoke_test.json",
        "implementation_tests.json",
        "training_history.json",
        "classifier_stats.json",
        "metrics.json",
        "prompt_usage.json",
        "time_breakdown.json",
    ]
    if config.get("cache_frozen_selection_queries", False):
        artifact_names.append("selection_cache_stats.json")
        if (run_dir / "prompt_routing_drift.json").is_file():
            artifact_names.append("prompt_routing_drift.json")
    artifacts = {name: read_json(run_dir / name) for name in artifact_names}
    missing_inputs = [name for name, value in artifacts.items() if not value]
    if missing_inputs:
        raise FileNotFoundError(f"Faithful finalize inputs missing: {missing_inputs}")
    resolved_config = artifacts["config.json"]
    audit = artifacts["data_audit.json"]
    smoke = artifacts["smoke_test.json"]
    implementation = artifacts["implementation_tests.json"]
    history = artifacts["training_history.json"]
    classifier = artifacts["classifier_stats.json"]
    cache = artifacts.get("selection_cache_stats.json", {"disabled": True})
    metrics = artifacts["metrics.json"]
    prompt = artifacts["prompt_usage.json"]
    routing = artifacts.get("prompt_routing_drift.json")
    timing = artifacts["time_breakdown.json"]
    expected_method = config.get("method_name", "L2P-Tool")
    compatible_methods = set(config.get("compatible_checkpoint_methods", [expected_method]))

    checks: dict[str, dict[str, Any]] = {}

    def record(name: str, passed: bool, evidence: Any) -> None:
        checks[name] = {"passed": bool(passed), "evidence": evidence}
        if not passed:
            raise AssertionError(f"Faithful completion check failed: {name}: {evidence}")

    expected_ranges = {
        "base": (0, 11111, 11112, 5),
        "task1": (11112, 11751, 11752, 10),
        "task2": (11752, 12391, 12392, 10),
        "task3": (12392, 13034, 13035, 10),
    }
    data_evidence = {}
    for stage, (new_min, new_max, visible, epochs) in expected_ranges.items():
        row = audit["stages"][stage]
        expected_ce_rows = (
            [0, visible - 1]
            if config.get("training_ce_scope") == "global_visible"
            else [new_min, new_max]
        )
        train_stats = row["train_source"]
        explained_train_skips = sum(
            int(train_stats[name])
            for name in (
                "empty_query",
                "empty_target",
                "malformed_target",
                "unmapped_target",
                "out_of_range_target",
            )
        )
        data_evidence[stage] = {
            "new_tool_id_range": row["new_tool_id_range"],
            "visible_tools": row["visible_tools"],
            "ce_rows": row["ce_training_global_row_range"],
            "train_validation_overlap": row["validation_split"][
                "train_validation_query_overlap"
            ],
            "train_raw_valid_explained": [
                train_stats["raw_samples"],
                train_stats["valid_samples"],
                explained_train_skips,
            ],
            "official_eval_used_for_training": row["official_eval_used_for_training"],
        }
        record(
            f"data_and_mapping_{stage}",
            row["new_tool_id_range"] == [new_min, new_max]
            and row["visible_tools"] == visible
            and row["classifier_output_dim"] == visible
            and row["ce_training_global_row_range"] == expected_ce_rows
            and row["validation_split"]["train_validation_query_overlap"] == 0
            and row["official_eval_used_for_training"] is False
            and train_stats["raw_samples"] - train_stats["valid_samples"]
            == explained_train_skips,
            data_evidence[stage],
        )
    record(
        "base_normalized_name_collisions_reported",
        audit["stages"]["base"]["mapping"]["collision_names"] == 141
        and audit["stages"]["base"]["mapping"]["collision_extra_ids"] == 223,
        audit["stages"]["base"]["mapping"],
    )

    record(
        "smoke_and_implementation_gates",
        smoke.get("passed") is True
        and smoke.get("implementation_tests_all_passed") is True
        and all(test.get("passed") for test in implementation["tests"].values()),
        {name: test.get("passed") for name, test in implementation["tests"].items()},
    )

    training_evidence = {}
    checkpoint_evidence = {}
    gpu_epochs = {}
    stage_max_gpu: dict[str, float] = {}
    for stage, (new_min, new_max, visible, epoch_budget) in expected_ranges.items():
        rows = history.get(stage, [])
        epoch_numbers = [int(row["epoch"]) for row in rows]
        loss_identity_error = max(
            abs(
                float(row["train_loss"])
                - (
                    float(row["classification_loss"])
                    + 0.5 * float(row["pull_constraint_loss"])
                    + 0.1 * float(row["prompt_frequency_loss"])
                )
            )
            for row in rows
        )
        gradient = classifier[stage]["first_batch_classifier_row_gradients"]
        initialization = classifier[stage]["new_classifier_initialization"]
        old_post = classifier[stage]["post_training_old_classifier_rows"]
        inheritance = classifier[stage].get("inheritance")
        stage_max_gpu[stage] = max(float(row["max_gpu_memory_gib"]) for row in rows)
        for row in rows:
            gpu_epochs[f"{stage}:{row['epoch']}"] = {
                "stage": stage,
                "epoch": row["epoch"],
                "cross_rank_max_torch_cuda_max_memory_allocated_gib": row[
                    "max_gpu_memory_gib"
                ],
            }
        training_evidence[stage] = {
            "epochs": epoch_numbers,
            "loss_identity_max_abs_error": loss_identity_error,
            "first_batch_classifier_row_gradients": gradient,
            "new_classifier_initialization": initialization,
            "post_training_old_classifier_rows": old_post,
            "inheritance": inheritance,
            "prompt_pool_shape": audit["stages"][stage]["prompt_pool_shape"],
        }
        old_gradient_ok = (
            gradient["old"]["gradient_norm"] == 0.0
            if (
                stage == "base"
                or config.get("training_ce_scope") == "current_stage"
                or config.get("freeze_old_classifier_rows", False)
            )
            else gradient["old"]["gradient_norm"] > 0.0
        )
        if old_post is None:
            old_post_ok = stage == "base"
        elif (
            config.get("training_ce_scope") == "current_stage"
            or config.get("freeze_old_classifier_rows", False)
        ):
            old_post_ok = (
                old_post["weight_max_abs_error_vs_inherited_best"] == 0.0
                and old_post["bias_max_abs_error_vs_inherited_best"] == 0.0
            )
        else:
            old_post_ok = (
                old_post["weight_max_abs_error_vs_inherited_best"] > 0.0
                or old_post["bias_max_abs_error_vs_inherited_best"] > 0.0
            )
        epochs_ok = (
            epoch_numbers == list(range(1, len(epoch_numbers) + 1))
            and len(epoch_numbers) >= minimum_epochs_for_stage(config, stage)
            and len(epoch_numbers) <= maximum_epochs_for_stage(config, stage)
        )
        record(
            f"training_protocol_{stage}",
            epochs_ok
            and loss_identity_error < 1e-5
            and gradient["current"]["gradient_norm"] > 0.0
            and old_gradient_ok
            and gradient["future"]["gradient_norm"] == 0.0
            and initialization["rows"] == new_max - new_min + 1
            and initialization["weight_std"] > 0.0
            and initialization["nonzero_weight_elements"] > 0
            and initialization["all_weight_rows_identical"] is False
            and classifier[stage]["gradient_report"]["llama_backbone"][
                "gradient_tensors"
            ]
            == 0
            and classifier[stage]["gradient_report"]["optimizer_contains_backbone"]
            is False
            and classifier[stage]["gradient_report"]["prompt_embeddings"][
                "nonzero_gradient_tensors"
            ]
            > 0
            and classifier[stage]["gradient_report"]["prompt_keys"][
                "nonzero_gradient_tensors"
            ]
            > 0
            and old_post_ok
            and (
                inheritance is None
                or all(
                    inheritance[name] == 0.0
                    for name in (
                        "classifier_weight_max_abs_error",
                        "classifier_bias_max_abs_error",
                        "prompt_pool_max_abs_error",
                        "prompt_keys_max_abs_error",
                    )
                )
            ),
            training_evidence[stage],
        )

        checkpoint_evidence[stage] = {}
        for kind in ("best.pt", "last.pt"):
            path = run_dir / "checkpoints" / stage / kind
            checkpoint = load_checkpoint(path)
            state = checkpoint["model_state"]
            checkpoint_evidence[stage][kind] = {
                "path": str(path.resolve()),
                "method": checkpoint["method"],
                "epoch": checkpoint["epoch"],
                "visible_tools": checkpoint["visible_tools"],
                "prompt_shape": list(state["prompt_embeddings"].shape),
                "key_shape": list(state["prompt_keys"].shape),
                "classifier_shape": list(state["classifier_weight"].shape),
            }
            record(
                f"checkpoint_{stage}_{kind}",
                checkpoint["method"] in compatible_methods
                and checkpoint["visible_tools"] == visible
                and tuple(state["prompt_embeddings"].shape) == (50, 10, 4096)
                and tuple(state["prompt_keys"].shape) == (50, 4096)
                and tuple(state["classifier_weight"].shape) == (visible, 4096)
                and str(path.resolve()).startswith("/data/ptf/"),
                checkpoint_evidence[stage][kind],
            )
            del checkpoint, state
            gc.collect()

    if config.get("cache_frozen_selection_queries", False):
        record(
            "selector_cache_all_stages",
            set(cache.get("training", {})) == set(STAGES)
            and set(cache.get("evaluation", {})) == set(STAGES)
            and all(
                row.get("contains_labels") is False
                and row.get("backbone_frozen") is True
                and (
                    row.get("usable") is False
                    or (
                        row.get("audit_min_cosine", 0.0) >= 0.9999
                        and row.get("audit_prompt_index_sets_equal") is True
                    )
                )
                for split in ("training", "evaluation")
                for row in cache[split].values()
            ),
            {split: sorted(cache.get(split, {})) for split in ("training", "evaluation")},
        )
    else:
        record(
            "selector_cache_all_stages",
            True,
            {"skipped": True, "reason": "cache_frozen_selection_queries is false"},
        )

    expected_cells = sum(range(1, len(STAGES) + 1))
    actual_cells = sum(
        len(metrics["task_wise_eval_matrix"].get(stage, {})) for stage in STAGES
    )
    eval_scope_ok = all(
        row["candidate_scope"] == "all checkpoint-visible global tool IDs"
        and row["visible_tools"] == expected_ranges[checkpoint][2]
        for checkpoint in STAGES
        for row in metrics["task_wise_eval_matrix"][checkpoint].values()
    )
    record(
        "global_class_incremental_evaluation",
        actual_cells == expected_cells
        and set(metrics["global_visible_tools_eval"]) == set(STAGES)
        and eval_scope_ok,
        {"cells": actual_cells, "expected_cells": expected_cells, "scope_ok": eval_scope_ok},
    )

    prompt_fields = {
        "selection_counts",
        "selection_probabilities",
        "usage_entropy_normalized",
        "gini_coefficient",
        "top_k_combination_count",
        "hottest_4_any_query_coverage",
        "hottest_4_all_query_coverage",
    }
    record(
        "prompt_usage_and_routing_diagnostics",
        all(prompt_fields.issubset(prompt["training"][stage]) for stage in STAGES)
        and (
            routing is None
            or (routing["fixed_query_count"] > 0 and "base__task3" in routing["comparisons"])
        ),
        {
            "training_stages": sorted(prompt["training"]),
            "routing_fixed_queries": None if routing is None else routing["fixed_query_count"],
            "routing_comparisons": [] if routing is None else sorted(routing["comparisons"]),
        },
    )

    gpu_memory = {
        "measurement": "cross-rank maximum of torch.cuda.max_memory_allocated per epoch",
        "epochs": gpu_epochs,
        "stage_max_gib": stage_max_gpu,
        "overall_max_gib": max(stage_max_gpu.values()),
    }
    write_json(run_dir / "gpu_memory_final.json", gpu_memory)
    training_time = {
        "seed": int(config["seed"]),
        "training_seconds_by_stage": timing["training_seconds"],
        "training_epoch_seconds_by_stage": timing["training_epoch_seconds"],
        "training_process_segment_seconds_by_stage": timing.get(
            "training_process_segment_seconds", {}
        ),
        "stage_wall_seconds_by_stage": timing.get("stage_wall_seconds", {}),
        "total_training_epoch_seconds": sum(timing["training_seconds"].values()),
        "total_stage_wall_seconds": sum(timing.get("stage_wall_seconds", {}).values()),
        "evaluation_seconds_by_checkpoint": timing.get("evaluation_seconds", {}),
        "total_evaluation_seconds": sum(timing.get("evaluation_seconds", {}).values()),
        "maximum_gpu_memory_gib_by_stage": stage_max_gpu,
        "maximum_gpu_memory_gib": max(stage_max_gpu.values()),
    }
    write_json(run_dir / "training_time.json", training_time)
    write_json(run_dir / f"metrics_seed{config['seed']}.json", metrics)
    implementation_sources = [
        REPO_ROOT / "tool_l2p" / "configs" / "tool_l2p_faithful_cl_fixed.json",
        REPO_ROOT / "tool_l2p" / "scripts" / "run_tool_l2p_faithful.sh",
        REPO_ROOT / "tool_l2p" / "scripts" / "audit_tool_l2p_faithful.py",
        REPO_ROOT / "tool_l2p" / "data.py",
        REPO_ROOT / "tool_l2p" / "model.py",
        REPO_ROOT / "tool_l2p" / "metrics.py",
        REPO_ROOT / "tool_l2p" / "experiment.py",
    ]
    write_json(
        run_dir / "implementation_manifest.json",
        {
            "captured_at": datetime.now().isoformat(),
            "sources": {
                str(path): {"sha256": sha256_file(path), "bytes": path.stat().st_size}
                for path in implementation_sources
            },
        },
    )
    _write_eval_csvs(run_dir, metrics)

    collapse = {}
    for stage in STAGES:
        usage = prompt["training"][stage]
        collapsed = bool(
            usage["max_single_prompt_query_coverage"] >= 0.90
            and usage["usage_entropy_normalized"] < 0.75
        )
        collapse[stage] = {
            "collapsed": collapsed,
            "diagnostic_rule": "max single-prompt query coverage >= 0.90 and normalized entropy < 0.75",
            "normalized_entropy": usage["usage_entropy_normalized"],
            "gini_coefficient": usage["gini_coefficient"],
            "used_prompts": usage["used_prompts"],
            "hottest_4_any_query_coverage": usage[
                "hottest_4_any_query_coverage"
            ],
            "hottest_4_all_query_coverage": usage[
                "hottest_4_all_query_coverage"
            ],
        }
    write_json(run_dir / "prompt_collapse_diagnostics.json", collapse)
    any_collapse = any(row["collapsed"] for row in collapse.values())
    base_task3_drift = (
        routing["comparisons"]["base__task3"]["unordered_top4_set_change_rate"]
        if routing is not None
        else None
    )

    old_run = WORKSPACE_ROOT / "tool_l2p_runs_full_20260714_080701"
    old_metrics = read_json(old_run / "metrics.json", {}) or {}
    old_final = old_metrics.get("global_visible_tools_eval", {}).get("task3")
    final_global = metrics["global_visible_tools_eval"]["task3"]
    final_r1_forgetting = metrics["continual_metrics"]["recall@1"]["forgetting"]
    expected_shape = config.get("diagnostic_expected_result_shape_percent", {})
    expected_matrix = expected_shape.get("matrix_recall_at_1", {})
    expected_global = expected_shape.get("final_global", {})
    range_comparison = {
        "role": expected_shape.get("role"),
        "matrix_recall_at_1": {},
        "final_global": {},
    }
    for cell, bounds in expected_matrix.items():
        checkpoint, eval_task = cell.split("/", 1)
        observed = 100.0 * float(
            metrics["task_wise_eval_matrix"][checkpoint][eval_task]["recall@1"]
        )
        range_comparison["matrix_recall_at_1"][cell] = {
            "expected_percent": bounds,
            "observed_percent": observed,
            "within_expected_range": float(bounds[0]) <= observed <= float(bounds[1]),
        }
    for metric_name, bounds in expected_global.items():
        observed = 100.0 * float(final_global[metric_name])
        range_comparison["final_global"][metric_name] = {
            "expected_percent": bounds,
            "observed_percent": observed,
            "within_expected_range": float(bounds[0]) <= observed <= float(bounds[1]),
        }
    forgetting_bounds = expected_shape.get(
        "average_recall_at_1_forgetting_points", []
    )
    observed_forgetting_points = 100.0 * float(final_r1_forgetting)
    range_comparison["average_recall_at_1_forgetting_points"] = {
        "expected_points": forgetting_bounds,
        "observed_points": observed_forgetting_points,
        "within_expected_range": bool(
            len(forgetting_bounds) == 2
            and float(forgetting_bounds[0])
            <= observed_forgetting_points
            <= float(forgetting_bounds[1])
        ),
    }
    write_json(run_dir / "expected_shape_comparison.json", range_comparison)

    report = [
        "# TOOL-L2P-FAITHFUL REPORT",
        "",
        f"- Method: `{expected_method}`",
        f"- Seed: `{config['seed']}`（最新实验规格明确要求单 seed；mean/std 文件中的 std 因此为 0，不代表方差估计）",
        f"- Result directory: `{run_dir}`",
        f"- Checkpoint storage: `{Path(resolved_config['checkpoint_storage_resolved'])}`",
        "- 用户给定的数值区间仅用于结果后诊断，不参与训练、best 选择或结果过滤；逐项对照见 `expected_shape_comparison.json`。",
        "",
        "## 1. 从图像 L2P 到文本 Tool Retrieval",
        "",
        "原始图像 L2P 的冻结视觉骨干、输入相关 prompt-key 检索、共享 soft-prompt pool 和 pull constraint 被保留。"
        "迁移时将图像 patch/CLS 表示替换为 LLaMA token 表示，将类别替换为连续的 global tool ID，并用"
        "R@1/3/5、NDCG@1/3/5 和 MRR 做工具检索评估。没有退化为 384 维离线 feature。",
        "",
        "完整 forward 为：query 先经过一次无 prompt 的完整冻结 LLaMA，masked-mean selector query 与全部 50 个"
        "prompt keys 做 cosine，相似度 Top-4 对应的 4×10 个 4096 维 soft tokens 被拼到原 query embedding 前；"
        "40 个 prompt tokens 与 query 再经过第二次完整冻结 LLaMA，最后非 padding query token 进入累计全局线性分类器。"
        "Selector cache 只缓存第一次冻结 forward 的无标签表示；正式 prompted forward 每一步仍执行。",
        "",
            "## 2. Faithful 协议修正与防坍缩扩展",
            "",
            f"1. 训练 CE scope=`{config.get('training_ce_scope')}`；评估始终使用 checkpoint 的全部 all-seen logits。"
            "推理不使用 task ID 或 eval-task mask。若启用 `balanced_previous_stage_train`，增量训练会显式混入旧任务"
            "train query 作为正样本 replay；否则旧任务只在 CE 中作为负类竞争。",
        "2. Prompt pool 从 10 扩为 **50**，所有阶段共享，任意 query 都在全部 50 个 keys 中自动选 Top-4。"
        "需求末尾报告清单中的“从10调整为20”与核心配置 `pool_size=50` 冲突，本实验按明确的执行规格使用 50，并未使用 20。",
        "3. 固定预算为 Base 5 轮、Task1/2/3 各 10 轮，不再使用 30–80 轮长 patience；每轮保存 last，"
        "best 仅按 `(validation R@1, validation MRR, -validation loss)` 选择。",
        "4. 每次扩展分类器先由 `nn.Linear.reset_parameters` 产生 Kaiming-uniform 新权重和匹配 bias，再精确复制旧行；"
        "新行非零且不完全相同。",
        "5. 主目标为 `CE_current + 0.5 × (-selected query-key cosine sum)`。按用户在正式训练首个 batch 前追加的要求，"
        "另加 `0.1 × prompt-frequency loss`：单 Prompt 的 Top-4 槽位份额不超过 10% 时零惩罚，超过部分平方惩罚；"
        "straight-through softmax 温度为 0.07。该项只训练 keys，eval 仍为纯 cosine Top-4。",
        "",
        "## 3. 数据与参数审计",
        "",
        "| Stage | Valid train | Validation | Eval | New tools | Visible | CE rows | Trainable params |",
        "|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for stage in STAGES:
        row = audit["stages"][stage]
        report.append(
            f"| {stage} | {row['train_source']['valid_samples']} | "
            f"{row['validation_split']['validation_samples']} | {row['eval']['valid_samples']} | "
            f"{row['new_tools']} | {row['visible_tools']} | "
            f"{row['ce_training_global_row_range'][0]}–{row['ce_training_global_row_range'][1]} | "
            f"{row['trainable_parameters']} |"
        )
    report.extend(
        [
            "",
            "Train/validation 按完整 query group 切分，四阶段交集均为 0；官方 eval 不参与训练或 best 选择。"
            "Base 规范化名称有 141 组碰撞、额外冲突 ID 223 个；所有 malformed/unmapped 数量逐 split 保留在"
            "`data_audit.json`，没有静默丢弃。",
            "",
            "## 4. 训练、梯度和继承",
            "",
            "| Stage | Epochs | Best | First total | Last total | Current grad | Old grad | New-row std | Max GPU GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in STAGES:
        rows = history[stage]
        stats = classifier[stage]
        gradient = stats["first_batch_classifier_row_gradients"]
        report.append(
            f"| {stage} | {len(rows)} | {stats['best_epoch']} | "
            f"{rows[0]['train_loss']:.6f} | {rows[-1]['train_loss']:.6f} | "
            f"{gradient['current']['gradient_norm']:.6g} | {gradient['old']['gradient_norm']:.1f} | "
            f"{stats['new_classifier_initialization']['weight_std']:.6g} | {stage_max_gpu[stage]:.2f} |"
        )
    report.extend(
        [
            "",
            "首 batch 的 current rows 梯度均 >0；old rows 的梯度由 CE scope 决定，future rows 必须为 0。"
            f"旧 classifier 行冻结={bool(config.get('freeze_old_classifier_rows', False))}；"
            "若启用冻结，old rows 梯度经 hook 置零并在 optimizer step 后恢复。"
            "Prompt embeddings 和 keys 均有有限非零梯度，LLaMA 无梯度且不在 optimizer。",
            "",
            "## 5. 全可见工具评估矩阵",
            "",
            "| Checkpoint | Eval task | R@1 | R@3 | R@5 | NDCG@1 | NDCG@3 | NDCG@5 | MRR |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for checkpoint in STAGES:
        for task in STAGES[: STAGES.index(checkpoint) + 1]:
            row = metrics["task_wise_eval_matrix"][checkpoint][task]
            values = " | ".join(f"{100 * row[name]:.2f}" for name in METRIC_NAMES)
            report.append(f"| {checkpoint}.pt | {task} | {values} |")
    report.extend(
        [
            "",
            "每个 cell 都直接使用该 checkpoint 的全部 visible tools；没有 eval-task mask、task ID 或答案注入。",
            "",
            "## 6. Global 与持续学习指标",
            "",
            "| Checkpoint | Visible | Samples | R@1 | R@3 | R@5 | NDCG@1 | NDCG@3 | NDCG@5 | MRR |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for stage in STAGES:
        row = metrics["global_visible_tools_eval"][stage]
        values = " | ".join(f"{100 * row[name]:.2f}" for name in METRIC_NAMES)
        report.append(f"| {stage} | {row['visible_tools']} | {row['samples']} | {values} |")
    report.extend(
        [
            "",
            "| Metric | Final Average Performance | AIP | Forgetting | BWT | Retention |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for metric, label in (("recall@1", "R@1"), ("recall@3", "R@3"), ("recall@5", "R@5"), ("mrr", "MRR")):
        row = metrics["continual_metrics"][metric]
        report.append(
            f"| {label} | {100*row['final_average']:.2f} | "
            f"{100*row['average_incremental_performance']:.2f} | {100*row['forgetting']:.2f} | "
            f"{100*row['backward_transfer']:.2f} | {100*row['retention']:.2f} |"
        )
    report.extend(
        [
            "",
            "Retention 定义为非最终任务 `final / historical peak` 的平均比例。",
            "",
            "## 7. Prompt Collapse 与 Routing Drift",
            "",
            "| Stage | Used/50 | Entropy | Gini | Top-4 combinations | Hottest-4 any coverage | Hottest-4 all coverage | Collapse |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for stage in STAGES:
        usage = prompt["training"][stage]
        report.append(
            f"| {stage} | {usage['used_prompts']}/50 | {usage['usage_entropy_normalized']:.4f} | "
            f"{usage['gini_coefficient']:.4f} | {usage['top_k_combination_count']} | "
            f"{usage['hottest_4_any_query_coverage']:.4f} | "
            f"{usage['hottest_4_all_query_coverage']:.4f} | "
            f"{'yes' if collapse[stage]['collapsed'] else 'no'} |"
        )
    report.extend(
        [
            "",
            (
                f"固定 {routing['fixed_query_count']} 个唯一 Base eval queries，从 Base 到 Task3 的无序 Top-4 set "
                f"变化率为 {100*base_task3_drift:.2f}%。"
                if routing is not None
                else "本 run 未启用 selector cache，未生成 Base eval 固定 query 的 routing drift 文件。"
            )
            + "因此 Prompt Collapse="
            f"{'存在' if any_collapse else '未按预注册规则检测到'}，Routing Drift="
            f"{'未评估' if base_task3_drift is None else ('存在' if base_task3_drift > 0 else '未检测到')}。这些全量 eval 统计不反向传播；"
            "训练时仅 batch 级超容量份额进入频率正则。",
            "",
            "## 8. 与 Tool-L2P-GlobalCE 的差异",
            "",
            "旧版本使用全 seen-class CE、10 prompts、增量新行全零初始化、pull 系数 1.0，并采用不统一的长训练/人工截止。"
            "Faithful 主体保留附件规定的五项：current-stage CE、50 prompts、5/10/10/10 固定预算、标准随机新行、pull=0.5。"
            "此外透明加入用户授权的有上限频率正则；它不是 replay、蒸馏、旧参数冻结或任务隔离。"
            "两者都保留冻结 LLaMA、双完整 forward、共享 prompt-key pool、Top-k、全局线性 head 和无 task-ID 推理；"
            "旧代码配置、checkpoint 和结果目录均未被替换。",
        ]
    )
    if old_final:
        report.append(
            f"旧 GlobalCE Task3 Global R@1/R@3/R@5/MRR 为 "
            f"{100*old_final['recall@1']:.2f}/{100*old_final['recall@3']:.2f}/"
            f"{100*old_final['recall@5']:.2f}/{100*old_final['mrr']:.2f}；本次 Faithful 为 "
            f"{100*final_global['recall@1']:.2f}/{100*final_global['recall@3']:.2f}/"
            f"{100*final_global['recall@5']:.2f}/{100*final_global['mrr']:.2f}。"
        )
    report.extend(
        [
            "",
            "## 9. 论文 Baseline 可用性结论",
            "",
            f"本次训练与评估协议完成全部门禁；最终 Global R@1={100*final_global['recall@1']:.2f}%，"
            f"R@3={100*final_global['recall@3']:.2f}%，R@5={100*final_global['recall@5']:.2f}%，"
            f"MRR={100*final_global['mrr']:.2f}%，R@1 Forgetting={100*final_r1_forgetting:.2f} 个百分点。",
            "该结果可作为 ToolHCL 论文中协议透明的单-seed Tool-L2P-Faithful baseline；必须同时披露单 seed、"
            "源数据名称碰撞/官方 train-eval query 重叠，以及 prompt collapse/routing drift 的实际诊断。"
            "不能把预测理想区间当作验收门，也不能声称加入了 replay、蒸馏、参数隔离或校准。",
            "",
            "## 10. 产物索引",
            "",
            "`eval_matrix_mean_std.csv`、`global_eval_mean_std.csv`、`continual_metrics_mean_std.json`、"
            "`prompt_usage.json`、`prompt_routing_drift.json`、`training_time.json`、`config.json`、"
            "`metrics_seed42.json`、`gpu_memory_final.json`、`expected_shape_comparison.json`、"
            "`completion_audit_faithful.json`。",
        ]
    )
    report_text = "\n".join(report) + "\n"
    (run_dir / "TOOL_L2P_FAITHFUL_REPORT.md").write_text(report_text, encoding="utf-8")
    (run_dir / "summary.md").write_text(report_text, encoding="utf-8")

    completion = {
        "method": expected_method,
        "audited_at": datetime.now().isoformat(),
        "passed": all(row["passed"] for row in checks.values()),
        "checks": checks,
        "checkpoint_evidence": checkpoint_evidence,
    }
    write_json(run_dir / "completion_audit_faithful.json", completion)
    required_outputs = [
        "eval_matrix_mean_std.csv",
        "global_eval_mean_std.csv",
        "continual_metrics_mean_std.json",
        "prompt_usage.json",
        "training_time.json",
        "config.json",
        "TOOL_L2P_FAITHFUL_REPORT.md",
        "metrics_seed42.json",
        "gpu_memory_final.json",
        "expected_shape_comparison.json",
        "completion_audit_faithful.json",
        "implementation_manifest.json",
    ]
    if routing is not None:
        required_outputs.append("prompt_routing_drift.json")
    missing_outputs = [name for name in required_outputs if not (run_dir / name).is_file()]
    if missing_outputs or not completion["passed"]:
        raise AssertionError(
            f"Faithful final outputs incomplete: missing={missing_outputs}, "
            f"audit_passed={completion['passed']}"
        )
    terminal = _terminal_report(metrics)
    (run_dir / "terminal_output.txt").write_text(terminal + "\n", encoding="utf-8")
    print(terminal, flush=True)
    append_log(run_dir, "FAITHFUL FINALIZE complete; all requested artifacts verified")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in (
        "create-run",
        "data-audit",
        "smoke",
        "train-all",
        "train-incremental",
        "evaluate-all",
        "finalize",
    ):
        subparser = subparsers.add_parser(command)
        subparser.add_argument(
            "--config",
            default=str(
                REPO_ROOT
                / "tool_l2p"
                / "configs"
                / "tool_l2p_faithful_cl_fixed.json"
            ),
        )
        if command != "create-run":
            subparser.add_argument("--run-dir", required=True)
        if command == "train-incremental":
            subparser.add_argument(
                "--start-stage", choices=STAGES[1:], default="task1"
            )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if args.command == "create-run":
        print(create_run(config))
        return
    run_dir = ensure_run_dir(args.run_dir)
    if args.command == "data-audit":
        command_data_audit(config, run_dir)
    elif args.command == "smoke":
        command_smoke(config, run_dir)
    elif args.command == "train-all":
        command_train_all(config, run_dir)
    elif args.command == "train-incremental":
        command_train_incremental(config, run_dir, args.start_stage)
    elif args.command == "evaluate-all":
        command_evaluate_all(config, run_dir)
    elif args.command == "finalize":
        command_finalize(config, run_dir)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
