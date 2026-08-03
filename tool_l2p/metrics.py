"""Retrieval and continual-learning metrics for the global visible tool space."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable

import torch
import torch.nn.functional as F


METRIC_NAMES = ("recall@1", "recall@3", "recall@5", "ndcg@1", "ndcg@3", "ndcg@5", "mrr")


@dataclass
class RetrievalAccumulator:
    samples: int = 0
    recall_1: float = 0.0
    recall_3: float = 0.0
    recall_5: float = 0.0
    ndcg_1: float = 0.0
    ndcg_3: float = 0.0
    ndcg_5: float = 0.0
    reciprocal_rank: float = 0.0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, labels: torch.Tensor) -> None:
        if logits.ndim != 2 or labels.ndim != 1:
            raise ValueError(f"Expected logits [B,C] and labels [B], got {logits.shape}, {labels.shape}")
        if logits.shape[0] != labels.shape[0]:
            raise ValueError("Logit and label batch sizes differ")
        if labels.numel() and (labels.min() < 0 or labels.max() >= logits.shape[1]):
            raise ValueError("Evaluation label lies outside visible classifier rows")
        k = min(5, logits.shape[1])
        top = torch.topk(logits, k=k, dim=1, largest=True, sorted=True).indices
        target_scores = logits.gather(1, labels[:, None])
        # Deterministic stable rank: descending score, then ascending global ID
        # for exact ties. This avoids the false rank=1 produced by a strict-only
        # comparison when a freshly zero-initialized head ties every class.
        class_ids = torch.arange(logits.shape[1], device=logits.device)[None, :]
        ranks = (
            (logits > target_scores).sum(dim=1)
            + ((logits == target_scores) & (class_ids < labels[:, None])).sum(dim=1)
            + 1
        )
        self.update_rankings(top, ranks, labels)

    @torch.no_grad()
    def update_rankings(
        self, top: torch.Tensor, ranks: torch.Tensor, labels: torch.Tensor
    ) -> None:
        """Accumulate exact metrics from compact Top-K IDs and global ranks."""
        if top.ndim != 2 or ranks.ndim != 1 or labels.ndim != 1:
            raise ValueError("Expected top [B,K], ranks [B], and labels [B]")
        if top.shape[0] != labels.shape[0] or ranks.shape[0] != labels.shape[0]:
            raise ValueError("Ranking and label batch sizes differ")
        if ranks.numel() and int(ranks.min()) < 1:
            raise ValueError("Ranks must be one-based positive integers")
        k = top.shape[1]
        self.samples += labels.numel()
        self.reciprocal_rank += (1.0 / ranks.float()).sum().item()
        for cutoff, recall_attr, ndcg_attr in (
            (1, "recall_1", "ndcg_1"),
            (3, "recall_3", "ndcg_3"),
            (5, "recall_5", "ndcg_5"),
        ):
            effective = min(cutoff, k)
            hit = top[:, :effective].eq(labels[:, None]).any(dim=1)
            setattr(self, recall_attr, getattr(self, recall_attr) + hit.sum().item())
            positions = top[:, :effective].eq(labels[:, None]).float().argmax(dim=1) + 1
            discounted = torch.where(
                hit,
                1.0 / torch.log2(positions.float() + 1.0),
                torch.zeros_like(positions, dtype=torch.float32),
            )
            setattr(self, ndcg_attr, getattr(self, ndcg_attr) + discounted.sum().item())

    def merge(self, other: "RetrievalAccumulator") -> None:
        for field_name in self.__dataclass_fields__:
            setattr(self, field_name, getattr(self, field_name) + getattr(other, field_name))

    def compute(self) -> dict[str, float | int]:
        if self.samples == 0:
            raise ValueError("Cannot compute metrics for zero samples")
        return {
            "samples": self.samples,
            "recall@1": self.recall_1 / self.samples,
            "recall@3": self.recall_3 / self.samples,
            "recall@5": self.recall_5 / self.samples,
            "ndcg@1": self.ndcg_1 / self.samples,
            "ndcg@3": self.ndcg_3 / self.samples,
            "ndcg@5": self.ndcg_5 / self.samples,
            "mrr": self.reciprocal_rank / self.samples,
        }


@dataclass
class PromptUsageAccumulator:
    pool_size: int
    top_k: int
    counts: torch.Tensor = field(init=False)
    combinations: Counter = field(default_factory=Counter)
    combination_sets: Counter = field(default_factory=Counter)
    query_pair_cosine_sum: float = 0.0
    query_pair_cosine_count: int = 0

    def __post_init__(self):
        self.counts = torch.zeros(self.pool_size, dtype=torch.long)

    @torch.no_grad()
    def update(self, indices: torch.Tensor, query_norm: torch.Tensor | None = None) -> None:
        cpu_indices = indices.detach().cpu().long()
        self.counts += torch.bincount(cpu_indices.flatten(), minlength=self.pool_size)
        for row in cpu_indices.tolist():
            self.combinations[tuple(row)] += 1
            self.combination_sets[tuple(sorted(row))] += 1
        if query_norm is not None and query_norm.shape[0] > 1:
            q = F.normalize(query_norm.detach().float(), dim=-1).cpu()
            cosine = q @ q.transpose(0, 1)
            mask = ~torch.eye(q.shape[0], dtype=torch.bool)
            self.query_pair_cosine_sum += cosine[mask].sum().item()
            self.query_pair_cosine_count += int(mask.sum().item())

    def merge(self, other: "PromptUsageAccumulator") -> None:
        if self.pool_size != other.pool_size or self.top_k != other.top_k:
            raise ValueError("Prompt usage accumulators have incompatible shapes")
        self.counts += other.counts
        self.combinations.update(other.combinations)
        self.combination_sets.update(other.combination_sets)
        self.query_pair_cosine_sum += other.query_pair_cosine_sum
        self.query_pair_cosine_count += other.query_pair_cosine_count

    @torch.no_grad()
    def compute(self, prompt_keys: torch.Tensor) -> dict:
        total = int(self.counts.sum())
        if total == 0:
            raise ValueError("Cannot summarize empty prompt usage")
        probabilities = self.counts.double() / total
        nonzero = probabilities[probabilities > 0]
        entropy_nats = float(-(nonzero * nonzero.log()).sum())
        normalized_entropy = entropy_nats / math.log(self.pool_size) if self.pool_size > 1 else 1.0
        keys = F.normalize(prompt_keys.detach().float().cpu(), dim=-1)
        key_cosine = keys @ keys.transpose(0, 1)
        off_diagonal = key_cosine[~torch.eye(self.pool_size, dtype=torch.bool)]
        query_count = total // self.top_k
        sorted_counts = torch.sort(self.counts.double()).values
        indices = torch.arange(1, self.pool_size + 1, dtype=torch.double)
        gini = float(
            ((2.0 * indices - self.pool_size - 1.0) * sorted_counts).sum()
            / (self.pool_size * sorted_counts.sum())
        )
        hottest = torch.topk(self.counts, k=min(4, self.pool_size)).indices.tolist()
        hottest_set = set(hottest)
        hottest_any = sum(
            count
            for combination, count in self.combination_sets.items()
            if hottest_set.intersection(combination)
        )
        hottest_all = sum(
            count
            for combination, count in self.combination_sets.items()
            if hottest_set.issubset(combination)
        )
        return {
            "selection_counts": self.counts.tolist(),
            "selection_probabilities": probabilities.tolist(),
            "total_prompt_selections": total,
            "usage_entropy_nats": entropy_nats,
            "usage_entropy_normalized": normalized_entropy,
            "gini_coefficient": gini,
            "max_single_prompt_share": float(probabilities.max()),
            "max_single_prompt_query_coverage": float(
                self.counts.max().double() / (total / self.top_k)
            ),
            "used_prompts": int(torch.count_nonzero(self.counts)),
            "query_count": query_count,
            "top_k_combination_count": len(self.combination_sets),
            "hottest_4_prompt_ids": hottest,
            "hottest_4_selection_share": float(self.counts[hottest].sum() / total),
            "hottest_4_any_query_coverage": hottest_any / query_count,
            "hottest_4_all_query_coverage": hottest_all / query_count,
            "top_k_combinations": [
                {"prompt_ids": list(combo), "count": count}
                for combo, count in self.combination_sets.most_common(100)
            ],
            "prompt_key_mean_off_diagonal_cosine": float(off_diagonal.mean())
            if off_diagonal.numel()
            else 1.0,
            "query_mean_pairwise_cosine": self.query_pair_cosine_sum
            / self.query_pair_cosine_count
            if self.query_pair_cosine_count
            else None,
        }


def histogram_overlap(left: Iterable[float], right: Iterable[float]) -> float:
    """Histogram intersection in [0,1], used as task prompt-usage overlap."""
    a = list(left)
    b = list(right)
    if len(a) != len(b):
        raise ValueError("Prompt histograms have different pool sizes")
    return float(sum(min(x, y) for x, y in zip(a, b)))


def continual_summary(matrix: dict[str, dict[str, dict]], stages: list[str]) -> dict[str, dict]:
    """Compute A_t, final average, AIP, forgetting and BWT per metric."""
    result: dict[str, dict] = {}
    for metric in ("recall@1", "recall@3", "recall@5", "mrr"):
        stage_averages: list[float] = []
        for t, checkpoint in enumerate(stages):
            values = [matrix[checkpoint][task][metric] for task in stages[: t + 1]]
            stage_averages.append(sum(values) / len(values))
        final_values = [matrix[stages[-1]][task][metric] for task in stages]
        final_average = sum(final_values) / len(final_values)
        if len(stages) > 1:
            forgetting_values = []
            bwt_values = []
            for task_index, task in enumerate(stages[:-1]):
                historical = [
                    matrix[stages[checkpoint_index]][task][metric]
                    for checkpoint_index in range(task_index, len(stages) - 1)
                ]
                forgetting_values.append(max(historical) - matrix[stages[-1]][task][metric])
                bwt_values.append(
                    matrix[stages[-1]][task][metric]
                    - matrix[task][task][metric]
                )
            forgetting = sum(forgetting_values) / len(forgetting_values)
            bwt = sum(bwt_values) / len(bwt_values)
            retention_values = []
            for task_index, task in enumerate(stages[:-1]):
                historical = [
                    matrix[stages[checkpoint_index]][task][metric]
                    for checkpoint_index in range(task_index, len(stages))
                ]
                peak = max(historical)
                final = matrix[stages[-1]][task][metric]
                retention_values.append(final / peak if peak > 0 else 1.0)
            retention = sum(retention_values) / len(retention_values)
        else:
            forgetting = 0.0
            bwt = 0.0
            retention = 1.0
        result[metric] = {
            "stage_average_performance": {
                stage: value for stage, value in zip(stages, stage_averages)
            },
            "final_average": final_average,
            "average_incremental_performance": sum(stage_averages) / len(stage_averages),
            "forgetting": forgetting,
            "backward_transfer": bwt,
            "retention": retention,
            "retention_definition": "mean final/peak performance over non-final tasks",
        }
    return result
