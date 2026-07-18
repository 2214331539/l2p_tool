"""PyTorch L2P prompt pool adapted to a frozen LLaMA text encoder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class L2PModelConfig:
    pool_size: int = 10
    prompt_length: int = 10
    top_k: int = 4
    selection_pooling: str = "masked_mean"
    classification_pooling: str = "last_nonpad"
    init_scale: float = 0.02
    classifier_initialization: str = "zeros"


def prompt_frequency_regularization(
    similarity: torch.Tensor,
    prompt_indices: torch.Tensor,
    *,
    top_k: int,
    max_usage_fraction: float,
    temperature: float,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Penalize only over-capacity prompt usage with a straight-through gradient.

    ``max_usage_fraction`` is measured over all Top-k selection slots, so the
    uniform share is ``1 / pool_size``. Hard routing defines the forward loss
    value, while a temperature-scaled softmax supplies gradients to every
    prompt key. This leaves inference as exact cosine Top-k and deliberately
    permits hot prompts below the configured cap.
    """
    if similarity.ndim != 2 or prompt_indices.ndim != 2:
        raise ValueError("similarity and prompt_indices must both be rank-2")
    if similarity.shape[0] != prompt_indices.shape[0]:
        raise ValueError("similarity and prompt_indices batch sizes differ")
    if prompt_indices.shape[1] != int(top_k):
        raise ValueError("prompt_indices width differs from top_k")
    if not 0.0 < float(temperature):
        raise ValueError("prompt frequency temperature must be positive")
    pool_size = int(similarity.shape[1])
    uniform_fraction = 1.0 / pool_size
    collapse_fraction = 1.0 / int(top_k)
    if not uniform_fraction <= float(max_usage_fraction) < collapse_fraction:
        raise ValueError(
            "max_usage_fraction must lie between uniform usage and 1/top_k"
        )

    hard_routing = torch.zeros_like(similarity).scatter(
        1, prompt_indices, 1.0 / int(top_k)
    )
    soft_routing = torch.softmax(similarity / float(temperature), dim=-1)
    straight_through_routing = hard_routing + soft_routing - soft_routing.detach()
    usage_fraction = straight_through_routing.mean(dim=0)
    excess = F.relu(usage_fraction - float(max_usage_fraction))
    # Normalize the worst case (the same Top-k for every query) to one.
    collapse_excess = collapse_fraction - float(max_usage_fraction)
    normalization = int(top_k) * collapse_excess * collapse_excess
    loss = excess.square().sum() / normalization
    return loss, {
        "usage_fraction": usage_fraction.detach(),
        "maximum_usage_fraction": usage_fraction.detach().max(),
        "active_prompts": (usage_fraction.detach() > 0).sum(),
        "over_capacity_prompts": (usage_fraction.detach() > max_usage_fraction).sum(),
    }


class L2PToolModel(nn.Module):
    """A single global L2P pool and an incrementally expanded classifier.

    Prompt selection is based only on an unprompted frozen-backbone query
    representation. The selected embedding prompts are prepended at LLaMA's
    input embedding layer. There is no task ID, hierarchy, router, replay, or
    historical-row freezing in this model.
    """

    def __init__(self, backbone: nn.Module, num_tools: int, config: L2PModelConfig):
        super().__init__()
        if not 0 < config.top_k <= config.pool_size:
            raise ValueError("top_k must be positive and no greater than pool_size")
        self.backbone = backbone
        self.num_tools = int(num_tools)
        self.config = config
        self.hidden_size = int(backbone.config.hidden_size)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        self.backbone.eval()

        # Keep small trainable modules in FP32 even when the frozen backbone is
        # BF16. Prompts are cast at injection, preserving FP32 optimizer states.
        self.prompt_embeddings = nn.Parameter(
            torch.empty(config.pool_size, config.prompt_length, self.hidden_size)
        )
        self.prompt_keys = nn.Parameter(torch.empty(config.pool_size, self.hidden_size))
        nn.init.uniform_(self.prompt_embeddings, -config.init_scale, config.init_scale)
        nn.init.uniform_(self.prompt_keys, -config.init_scale, config.init_scale)

        self.classifier = nn.Linear(self.hidden_size, self.num_tools, dtype=torch.float32)
        if config.classifier_initialization == "zeros":
            # Backward-compatible Tool-L2P-GlobalCE behavior.
            nn.init.zeros_(self.classifier.weight)
            nn.init.zeros_(self.classifier.bias)
        elif config.classifier_initialization == "kaiming_uniform":
            # nn.Linear.__init__ already called reset_parameters(): Kaiming-uniform
            # weights and the matching uniform bias initialization.
            pass
        else:
            raise ValueError(
                "classifier_initialization must be 'zeros' or 'kaiming_uniform', "
                f"got {config.classifier_initialization!r}"
            )

    def train(self, mode: bool = True):
        super().train(mode)
        # A frozen encoder must remain deterministic during prompt training.
        self.backbone.eval()
        return self

    @staticmethod
    def _pool_hidden(hidden: torch.Tensor, attention_mask: torch.Tensor, mode: str) -> torch.Tensor:
        if mode == "masked_mean":
            mask = attention_mask.unsqueeze(-1).to(dtype=hidden.dtype)
            return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        if mode == "last_nonpad":
            index = attention_mask.long().sum(dim=1).sub(1).clamp_min(0)
            rows = torch.arange(hidden.shape[0], device=hidden.device)
            return hidden[rows, index]
        if mode == "last_position":
            return hidden[:, -1, :]
        raise ValueError(f"Unsupported pooling mode: {mode}")

    def encode_unprompted(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> torch.Tensor:
        """Frozen LLaMA query representation used only for key matching."""
        with torch.no_grad():
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                use_cache=False,
            )
            query = self._pool_hidden(
                outputs.last_hidden_state, attention_mask, self.config.selection_pooling
            )
        return query.float()

    def select_prompts(self, query: torch.Tensor) -> dict[str, torch.Tensor]:
        query_norm = F.normalize(query.float(), dim=-1, eps=1e-12)
        key_norm = F.normalize(self.prompt_keys, dim=-1, eps=1e-12)
        similarity = query_norm @ key_norm.transpose(0, 1)
        top_similarity, prompt_indices = torch.topk(
            similarity, k=self.config.top_k, dim=-1, largest=True, sorted=True
        )
        selected_keys = key_norm[prompt_indices]
        # Exact sign/construction used by original L2P:
        # total = CE - coeff * sum(selected_key * query_norm) / batch.
        reduce_similarity = (selected_keys * query_norm.unsqueeze(1)).sum() / query.shape[0]
        selected_prompts = self.prompt_embeddings[prompt_indices].flatten(1, 2)
        return {
            "prompt_indices": prompt_indices,
            "top_similarity": top_similarity,
            "reduce_similarity": reduce_similarity,
            "selected_prompts": selected_prompts,
            "all_similarity": similarity,
            "query_norm": query_norm,
        }

    def encode_prompted(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        selected_prompts: torch.Tensor,
    ) -> torch.Tensor:
        token_embeddings = self.backbone.get_input_embeddings()(input_ids)
        prompts = selected_prompts.to(dtype=token_embeddings.dtype)
        inputs_embeds = torch.cat([prompts, token_embeddings], dim=1)
        prompt_mask = torch.ones(
            (attention_mask.shape[0], prompts.shape[1]),
            device=attention_mask.device,
            dtype=attention_mask.dtype,
        )
        full_attention_mask = torch.cat([prompt_mask, attention_mask], dim=1)
        outputs = self.backbone(
            inputs_embeds=inputs_embeds,
            attention_mask=full_attention_mask,
            return_dict=True,
            use_cache=False,
        )
        # Pool only query token states. For last_nonpad, remove any right-pad
        # dependence while retaining ToolHCL's last-query-token representation.
        query_hidden = outputs.last_hidden_state[:, prompts.shape[1] :, :]
        return self._pool_hidden(
            query_hidden, attention_mask, self.config.classification_pooling
        ).float()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        selection_query: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if selection_query is None:
            selection_query = self.encode_unprompted(input_ids, attention_mask)
        selection = self.select_prompts(selection_query)
        representation = self.encode_prompted(
            input_ids, attention_mask, selection["selected_prompts"]
        )
        logits = self.classifier(representation)
        return {"logits": logits, "representation": representation, **selection}

    def trainable_state_dict(self) -> dict[str, Any]:
        return {
            "prompt_embeddings": self.prompt_embeddings.detach().cpu(),
            "prompt_keys": self.prompt_keys.detach().cpu(),
            "classifier_weight": self.classifier.weight.detach().cpu(),
            "classifier_bias": self.classifier.bias.detach().cpu(),
            "num_tools": self.num_tools,
            "model_config": asdict(self.config),
        }

    def load_trainable_state(
        self, state: dict[str, Any], require_same_classifier: bool = True
    ) -> dict[str, float | int]:
        old_tools = int(state["classifier_weight"].shape[0])
        if require_same_classifier and old_tools != self.num_tools:
            raise ValueError(f"checkpoint has {old_tools} rows; model has {self.num_tools}")
        if old_tools > self.num_tools:
            raise ValueError(f"cannot shrink classifier {old_tools} -> {self.num_tools}")
        if tuple(state["prompt_embeddings"].shape) != tuple(self.prompt_embeddings.shape):
            raise ValueError("prompt pool shape changed across stages")
        if tuple(state["prompt_keys"].shape) != tuple(self.prompt_keys.shape):
            raise ValueError("prompt key shape changed across stages")

        old_prompt = state["prompt_embeddings"].float()
        old_keys = state["prompt_keys"].float()
        old_weight = state["classifier_weight"].float()
        old_bias = state["classifier_bias"].float()
        with torch.no_grad():
            self.prompt_embeddings.copy_(old_prompt.to(self.prompt_embeddings.device))
            self.prompt_keys.copy_(old_keys.to(self.prompt_keys.device))
            self.classifier.weight[:old_tools].copy_(old_weight.to(self.classifier.weight.device))
            self.classifier.bias[:old_tools].copy_(old_bias.to(self.classifier.bias.device))

        result = {
            "old_classifier_rows": old_tools,
            "new_classifier_rows": self.num_tools,
            "classifier_weight_max_abs_error": float(
                (self.classifier.weight[:old_tools].detach().cpu() - old_weight).abs().max()
            ),
            "classifier_bias_max_abs_error": float(
                (self.classifier.bias[:old_tools].detach().cpu() - old_bias).abs().max()
            ),
            "prompt_pool_max_abs_error": float(
                (self.prompt_embeddings.detach().cpu() - old_prompt).abs().max()
            ),
            "prompt_keys_max_abs_error": float(
                (self.prompt_keys.detach().cpu() - old_keys).abs().max()
            ),
        }
        result["new_classifier_initialization"] = self.classifier_initialization_stats(
            old_tools
        )
        return result

    @torch.no_grad()
    def classifier_initialization_stats(self, first_new_row: int = 0) -> dict[str, Any]:
        """Describe newly initialized rows without an expensive all-row unique."""
        first_new_row = int(first_new_row)
        if not 0 <= first_new_row <= self.num_tools:
            raise ValueError("first_new_row lies outside the classifier")
        weight = self.classifier.weight[first_new_row:].detach().float().cpu()
        bias = self.classifier.bias[first_new_row:].detach().float().cpu()
        if weight.shape[0] == 0:
            return {
                "rows": 0,
                "weight_mean": None,
                "weight_std": None,
                "weight_norm": 0.0,
                "mean_row_norm": None,
                "bias_mean": None,
                "bias_std": None,
                "bias_norm": 0.0,
                "all_weight_rows_identical": None,
                "nonzero_weight_elements": 0,
            }
        all_identical = bool(
            weight.shape[0] > 1
            and torch.all(weight[1:] == weight[0]).item()
        )
        return {
            "rows": int(weight.shape[0]),
            "weight_mean": float(weight.mean()),
            "weight_std": float(weight.std(unbiased=False)),
            "weight_norm": float(weight.norm()),
            "mean_row_norm": float(weight.norm(dim=1).mean()),
            "bias_mean": float(bias.mean()),
            "bias_std": float(bias.std(unbiased=False)),
            "bias_norm": float(bias.norm()),
            "all_weight_rows_identical": all_identical,
            "nonzero_weight_elements": int(torch.count_nonzero(weight)),
        }

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [
            self.prompt_embeddings,
            self.prompt_keys,
            *self.classifier.parameters(),
        ]

    def parameter_report(self) -> dict[str, dict[str, int]]:
        def counts(parameters):
            params = list(parameters)
            return {
                "total": sum(parameter.numel() for parameter in params),
                "trainable": sum(
                    parameter.numel() for parameter in params if parameter.requires_grad
                ),
            }

        return {
            "llama_backbone": counts(self.backbone.parameters()),
            "prompt_embeddings": counts([self.prompt_embeddings]),
            "prompt_keys": counts([self.prompt_keys]),
            "projection_fusion": {"total": 0, "trainable": 0},
            "classifier": counts(self.classifier.parameters()),
        }


def gradient_report(model: L2PToolModel, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
    optimizer_ids = {
        id(parameter)
        for group in optimizer.param_groups
        for parameter in group["params"]
    }

    def module_gradient(parameters) -> dict[str, Any]:
        params = list(parameters)
        grads = [parameter.grad for parameter in params]
        present = [gradient for gradient in grads if gradient is not None]
        finite = all(bool(torch.isfinite(gradient).all()) for gradient in present)
        return {
            "parameters": sum(parameter.numel() for parameter in params),
            "gradient_tensors": len(present),
            "nonzero_gradient_tensors": sum(
                bool(torch.count_nonzero(gradient).item()) for gradient in present
            ),
            "grad_norm": float(
                torch.sqrt(
                    sum((gradient.detach().float().square().sum() for gradient in present), start=torch.tensor(0.0, device=present[0].device))
                ).cpu()
            )
            if present
            else 0.0,
            "finite": finite,
            "in_optimizer": any(id(parameter) in optimizer_ids for parameter in params),
        }

    report = {
        "llama_backbone": module_gradient(model.backbone.parameters()),
        "prompt_embeddings": module_gradient([model.prompt_embeddings]),
        "prompt_keys": module_gradient([model.prompt_keys]),
        "projection_fusion": {
            "parameters": 0,
            "gradient_tensors": 0,
            "nonzero_gradient_tensors": 0,
            "grad_norm": 0.0,
            "finite": True,
            "in_optimizer": False,
        },
        "classifier": module_gradient(model.classifier.parameters()),
    }
    report["optimizer_contains_backbone"] = any(
        id(parameter) in optimizer_ids for parameter in model.backbone.parameters()
    )
    report["all_finite"] = all(
        value.get("finite", True) for value in report.values() if isinstance(value, dict)
    )
    return report
