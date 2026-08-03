"""ToolHCL data parsing with stable global tool IDs and auditable skips."""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Sequence

import torch
from torch.utils.data import Dataset


STAGES = ("base", "task1", "task2", "task3", "task4")


def normalize_name(value: object) -> str:
    """Match ToolHCL's name normalization exactly."""
    return re.sub(r"[^a-zA-Z0-9]", "", str(value)).lower()


@dataclass(frozen=True)
class ToolSample:
    query: str
    label: int


@dataclass
class ParseStats:
    stage: str
    split: str
    raw_samples: int
    valid_samples: int
    empty_query: int
    empty_target: int
    malformed_target: int
    unmapped_target: int
    out_of_range_target: int
    duplicate_queries: int
    unique_queries: int
    unique_labels: int
    min_tool_id: int | None
    max_tool_id: int | None


@dataclass
class MappingStats:
    stage: str
    dictionary_records: int
    parsed_records: int
    unique_normalized_names: int
    collision_names: int
    collision_extra_ids: int
    min_tool_id: int
    max_tool_id: int
    contiguous_ids: bool


@dataclass
class StageData:
    stage: str
    train: list[ToolSample]
    eval: list[ToolSample]
    visible_tools: int
    new_tool_min: int
    new_tool_max: int
    new_tools: int
    train_stats: ParseStats
    eval_stats: ParseStats
    mapping_stats: MappingStats


def _extract_names_from_text(text: str) -> tuple[str | None, str | None]:
    api = re.search(r"API:\s*(.*?)\.(?:\s*API Description:|$)", text)
    tool = re.search(r"Tool:\s*(.*?)\.(?:\s*Description:|\s*API:|$)", text)
    if not (api and tool):
        return None, None
    return tool.group(1).strip(), api.group(1).strip()


def _stage_paths(toolhcl_root: str | os.PathLike[str], stage: str) -> dict[str, Path]:
    if stage not in STAGES:
        raise KeyError(f"Unknown stage {stage!r}; expected one of {STAGES}")
    root = Path(toolhcl_root).resolve()
    data = (root / "data").resolve() if (root / "data").exists() else root
    stage_candidates = (
        ("train", "base") if stage == "base" and (root / "data").exists()
        else ("base", "train") if stage == "base"
        else (stage,)
    )
    sub = next(
        (
            candidate
            for candidate in stage_candidates
            if (data / candidate / "raw" / "retrieval_train.json").exists()
        ),
        None,
    )
    if sub is None:
        raise FileNotFoundError(
            f"Could not find raw retrieval files for {stage} under {data}; "
            f"tried {stage_candidates}"
        )
    stage_root = data / sub
    paths = {
        "train": stage_root / "raw" / "retrieval_train.json",
        "eval": stage_root / "raw" / "retrieval_eval.json",
        "m_global": stage_root / "clusters" / "m_global.pt",
        "tool_to_l2": stage_root / "clusters" / "tool_to_l2.pt",
    }
    if not paths["m_global"].exists():
        paths["m_global"] = stage_root / "raw" / "m_global.pt"
    if not paths["tool_to_l2"].exists():
        paths["tool_to_l2"] = stage_root / "raw" / "tool_to_l2.pt"
    if stage == "base":
        tool_candidates = (
            stage_root / "raw" / "train_tools_with_id.json",
            stage_root / "raw" / "base_tools_with_id.json",
        )
    else:
        tool_candidates = (
            stage_root / "clusters" / f"{stage}_tools_with_id.json",
            stage_root / "clusters" / f"toolret_{stage}_tools_with_id.json",
            stage_root / "raw" / f"{stage}_tools_with_id.json",
            stage_root / "raw" / f"toolret_{stage}_tools_with_id.json",
        )
    paths["tools"] = next((path for path in tool_candidates if path.exists()), tool_candidates[0])
    for kind, path in paths.items():
        if not path.exists():
            raise FileNotFoundError(f"Missing ToolHCL {kind} file for {stage}: {path}")
    return paths


def load_stage_mapping(
    toolhcl_root: str | os.PathLike[str], stage: str
) -> tuple[dict[str, int], MappingStats]:
    """Load only the stage's label dictionary.

    Incremental retrieval files contain new-task labels only. Restricting their
    parser to the corresponding new dictionary prevents an identically named
    historical tool from silently changing a global label.
    """
    path = _stage_paths(toolhcl_root, stage)["tools"]
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    by_name: dict[str, list[int]] = defaultdict(list)
    parsed = 0
    all_ids: list[int] = []
    if stage == "base":
        if not isinstance(raw, list):
            raise TypeError(f"Base tool dictionary must be a list: {path}")
        for record in raw:
            tool_id = int(record["tool_id"])
            all_ids.append(tool_id)
            key = normalize_name(
                f"{record.get('api_name', '')}for{record.get('tool_name', '')}"
            )
            if key:
                by_name[key].append(tool_id)
                parsed += 1
    else:
        if not isinstance(raw, dict):
            raise TypeError(f"Incremental tool dictionary must be a dict: {path}")
        for tool_id_text, value in raw.items():
            tool_id = int(tool_id_text)
            all_ids.append(tool_id)
            text = value if isinstance(value, str) else value.get("text", "")
            tool_name, api_name = _extract_names_from_text(text)
            if tool_name and api_name:
                by_name[normalize_name(f"{api_name}for{tool_name}")].append(tool_id)
                parsed += 1

    # ToolHCL constructs a dict in source order, so the last collision wins.
    mapping = {name: ids[-1] for name, ids in by_name.items()}
    collision_lists = [ids for ids in by_name.values() if len(ids) > 1]
    unique_ids = sorted(set(all_ids))
    if not unique_ids:
        raise ValueError(f"No tool IDs parsed from {path}")
    stats = MappingStats(
        stage=stage,
        dictionary_records=len(raw),
        parsed_records=parsed,
        unique_normalized_names=len(by_name),
        collision_names=len(collision_lists),
        collision_extra_ids=sum(len(ids) - 1 for ids in collision_lists),
        min_tool_id=unique_ids[0],
        max_tool_id=unique_ids[-1],
        contiguous_ids=unique_ids == list(range(unique_ids[0], unique_ids[-1] + 1)),
    )
    return mapping, stats


def _extract_query_target(item: dict) -> tuple[str, str]:
    query = ""
    target = ""
    for turn in item.get("conversations", []):
        if turn.get("role") == "user":
            query = str(turn.get("content", "")).strip()
        elif turn.get("role") == "assistant":
            target = str(turn.get("content", "")).strip()
    return query, target


def parse_split(
    path: str | os.PathLike[str],
    mapping: dict[str, int],
    stage: str,
    split: str,
    visible_tools: int,
) -> tuple[list[ToolSample], ParseStats]:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise TypeError(f"Retrieval split must be a list: {path}")

    counters: Counter[str] = Counter()
    samples: list[ToolSample] = []
    for item in raw:
        query, target = _extract_query_target(item)
        if not query:
            counters["empty_query"] += 1
        if not target:
            counters["empty_target"] += 1
        if not query or not target:
            continue
        explicit_label = item.get("target_tool_id")
        if isinstance(explicit_label, str) and explicit_label.strip().isdigit():
            explicit_label = int(explicit_label.strip())
        if isinstance(explicit_label, int) and not isinstance(explicit_label, bool):
            # Transaction exports an authoritative global ID. Prefer it over
            # name lookup, which is ambiguous for colliding normalized names.
            label = int(explicit_label)
        else:
            match = re.match(r"<<(.+?)&&(.+?)>>", target)
            if not match:
                counters["malformed_target"] += 1
                continue
            key = normalize_name(f"{match.group(2).strip()}for{match.group(1).strip()}")
            if key not in mapping:
                counters["unmapped_target"] += 1
                continue
            label = int(mapping[key])
        if not 0 <= label < visible_tools:
            counters["out_of_range_target"] += 1
            continue
        samples.append(ToolSample(query=query, label=label))

    queries = [sample.query for sample in samples]
    labels = [sample.label for sample in samples]
    stats = ParseStats(
        stage=stage,
        split=split,
        raw_samples=len(raw),
        valid_samples=len(samples),
        empty_query=counters["empty_query"],
        empty_target=counters["empty_target"],
        malformed_target=counters["malformed_target"],
        unmapped_target=counters["unmapped_target"],
        out_of_range_target=counters["out_of_range_target"],
        duplicate_queries=len(queries) - len(set(queries)),
        unique_queries=len(set(queries)),
        unique_labels=len(set(labels)),
        min_tool_id=min(labels) if labels else None,
        max_tool_id=max(labels) if labels else None,
    )
    return samples, stats


@lru_cache(maxsize=None)
def load_stage_data(toolhcl_root: str | os.PathLike[str], stage: str) -> StageData:
    paths = _stage_paths(toolhcl_root, stage)
    # The authoritative classifier dimension is the first axis of ToolHCL's
    # cumulative transition tensor; it is derived, never hard-coded.
    m_global = torch.load(paths["m_global"], map_location="cpu", weights_only=False)
    visible_tools = int(m_global.shape[0])
    del m_global
    tool_to_l2 = torch.load(paths["tool_to_l2"], map_location="cpu", weights_only=False)
    mapped_ids = sorted(int(value) for value in tool_to_l2.keys())
    if mapped_ids != list(range(visible_tools)):
        raise AssertionError(
            f"{stage} tool_to_l2 is not exactly 0..{visible_tools - 1}: "
            f"count={len(mapped_ids)}, min={mapped_ids[0]}, max={mapped_ids[-1]}"
        )
    mapping, mapping_stats = load_stage_mapping(toolhcl_root, stage)
    train, train_stats = parse_split(
        paths["train"], mapping, stage, "train", visible_tools
    )
    eval_samples, eval_stats = parse_split(
        paths["eval"], mapping, stage, "eval", visible_tools
    )
    return StageData(
        stage=stage,
        train=train,
        eval=eval_samples,
        visible_tools=visible_tools,
        new_tool_min=mapping_stats.min_tool_id,
        new_tool_max=mapping_stats.max_tool_id,
        new_tools=mapping_stats.max_tool_id - mapping_stats.min_tool_id + 1,
        train_stats=train_stats,
        eval_stats=eval_stats,
        mapping_stats=mapping_stats,
    )


def query_group_split(
    samples: Sequence[ToolSample], validation_fraction: float, seed: int
) -> tuple[list[ToolSample], list[ToolSample]]:
    """Deterministically split whole query groups, preventing query leakage."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    threshold = round(validation_fraction * 1_000_000)
    train: list[ToolSample] = []
    validation: list[ToolSample] = []
    for sample in samples:
        digest = hashlib.sha256(f"{seed}\0{sample.query}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 1_000_000
        (validation if bucket < threshold else train).append(sample)
    overlap = {sample.query for sample in train} & {sample.query for sample in validation}
    if overlap:
        raise AssertionError(f"query-group split leaked {len(overlap)} queries")
    if not train or not validation:
        raise AssertionError("query-group split produced an empty partition")
    return train, validation


class ToolDataset(Dataset):
    def __init__(self, samples: Sequence[ToolSample]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> ToolSample:
        return self.samples[index]


class TokenizingCollator:
    def __init__(self, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __call__(self, samples: Sequence[ToolSample]) -> dict[str, object]:
        queries = [sample.query for sample in samples]
        encoded = self.tokenizer(
            queries,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": encoded.input_ids,
            "attention_mask": encoded.attention_mask,
            "labels": torch.tensor([sample.label for sample in samples], dtype=torch.long),
            "queries": queries,
        }


def build_data_audit(stages: Sequence[StageData], seed: int, validation_fraction: float) -> dict:
    by_stage: dict[str, dict] = {}
    query_sets: dict[tuple[str, str], set[str]] = {}
    previous_visible = 0
    for data in stages:
        expected_new_min = previous_visible
        if data.new_tool_min != expected_new_min:
            raise AssertionError(
                f"{data.stage} starts at global ID {data.new_tool_min}, expected {expected_new_min}"
            )
        if data.new_tool_max + 1 != data.visible_tools:
            raise AssertionError(
                f"{data.stage} dictionary ends at {data.new_tool_max} but classifier has "
                f"{data.visible_tools} rows"
            )
        train, validation = query_group_split(data.train, validation_fraction, seed)
        train_queries = {sample.query for sample in train}
        val_queries = {sample.query for sample in validation}
        eval_queries = {sample.query for sample in data.eval}
        query_sets[(data.stage, "train_source")] = {sample.query for sample in data.train}
        query_sets[(data.stage, "eval")] = eval_queries
        by_stage[data.stage] = {
            "visible_tools": data.visible_tools,
            "classifier_output_dim": data.visible_tools,
            "new_tools": data.new_tools,
            "new_tool_id_range": [data.new_tool_min, data.new_tool_max],
            "mapping": asdict(data.mapping_stats),
            "train_source": asdict(data.train_stats),
            "eval": asdict(data.eval_stats),
            "validation_split": {
                "seed": seed,
                "fraction": validation_fraction,
                "train_samples": len(train),
                "validation_samples": len(validation),
                "train_unique_queries": len(train_queries),
                "validation_unique_queries": len(val_queries),
                "train_validation_query_overlap": len(train_queries & val_queries),
            },
            "official_train_eval_query_overlap": len(
                {sample.query for sample in data.train} & eval_queries
            ),
            "eval_labels_visible": all(
                0 <= sample.label < data.visible_tools for sample in data.eval
            ),
        }
        previous_visible = data.visible_tools

    cross_stage: dict[str, dict[str, int]] = {}
    for left_index, left in enumerate(STAGES):
        for right in STAGES[left_index + 1 :]:
            cross_stage[f"{left}__{right}"] = {
                "train_query_overlap": len(
                    query_sets[(left, "train_source")] & query_sets[(right, "train_source")]
                ),
                "eval_query_overlap": len(query_sets[(left, "eval")] & query_sets[(right, "eval")]),
            }
    return {"stages": by_stage, "cross_stage_query_overlap": cross_stage}


def select_balanced_overfit_subset(
    samples: Iterable[ToolSample], labels: int = 8, per_label: int = 4
) -> list[ToolSample]:
    grouped: dict[int, list[ToolSample]] = defaultdict(list)
    for sample in samples:
        if len(grouped[sample.label]) < per_label:
            grouped[sample.label].append(sample)
    candidates = [label for label, group in grouped.items() if len(group) >= per_label]
    if len(candidates) < labels:
        raise ValueError(f"Only {len(candidates)} labels have {per_label} samples")
    result: list[ToolSample] = []
    for label in sorted(candidates)[:labels]:
        result.extend(grouped[label][:per_label])
    return result
