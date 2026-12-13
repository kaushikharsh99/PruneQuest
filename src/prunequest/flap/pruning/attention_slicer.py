"""
GQA-aware Attention Head and KV-group importance scoring, allocation, physical slicing,
and transactional backup/restore.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn
from transformers import PreTrainedModel


@dataclass
class HeadAllocationPlan:
    keep_kv_groups: Dict[int, List[int]]
    prune_kv_groups: Dict[int, List[int]]
    keep_q_heads: Dict[int, List[int]]
    keep_kv_heads: Dict[int, List[int]]
    target_ratio: float


def _get_layers(model: PreTrainedModel):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    raise AttributeError("Unsupported model architecture: layers not found.")


def _get_head_geometry(model: PreTrainedModel, attn: nn.Module) -> tuple[int, int, int]:
    """Return (num_q_heads, num_kv_heads, head_dim) for an attention module."""
    cfg = getattr(model, "config", None)
    num_q = getattr(attn, "num_heads", getattr(cfg, "num_attention_heads", 0))
    num_kv = getattr(attn, "num_key_value_heads", getattr(cfg, "num_key_value_heads", num_q))
    head_dim = getattr(attn, "head_dim", 0)
    if not head_dim and num_q:
        head_dim = attn.q_proj.out_features // num_q
    if num_q and attn.q_proj.out_features != num_q * head_dim and head_dim:
        num_q = attn.q_proj.out_features // head_dim
    if num_kv and attn.k_proj.out_features != num_kv * head_dim and head_dim:
        num_kv = attn.k_proj.out_features // head_dim
    return int(num_q), int(num_kv), int(head_dim)


class AttentionHeadScorer:
    """Computes GQA KV-group importance scores and head allocation plans."""

    @classmethod
    def score_kv_groups(
        cls,
        model: PreTrainedModel,
        activation_norms: Optional[Dict[int, torch.Tensor]] = None,
    ) -> Dict[int, torch.Tensor]:
        """
        Score each KV group per layer using weight magnitudes across q/k/v/o projections,
        optionally weighted by o_proj input activation norms.
        """
        layers = _get_layers(model)
        scores: Dict[int, torch.Tensor] = {}
        for l_idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None or not all(hasattr(attn, p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")):
                continue
            num_q, num_kv, head_dim = _get_head_geometry(model, attn)
            if num_kv <= 0 or num_q <= 0 or head_dim <= 0:
                continue
            group_size = max(1, num_q // num_kv)

            q_w = attn.q_proj.weight.detach().float().view(num_kv, group_size, head_dim, -1)
            k_w = attn.k_proj.weight.detach().float().view(num_kv, head_dim, -1)
            v_w = attn.v_proj.weight.detach().float().view(num_kv, head_dim, -1)
            o_w = attn.o_proj.weight.detach().float().view(-1, num_kv, group_size, head_dim)

            group_score = (
                q_w.pow(2).sum(dim=(1, 2, 3))
                + k_w.pow(2).sum(dim=(1, 2))
                + v_w.pow(2).sum(dim=(1, 2))
                + o_w.pow(2).sum(dim=(0, 2, 3))
            ).sqrt()

            if activation_norms and l_idx in activation_norms:
                act = activation_norms[l_idx].detach().float().to(group_score.device)
                if act.numel() == num_q * head_dim:
                    act_group = act.view(num_kv, group_size, head_dim).mean(dim=(1, 2))
                    group_score = group_score * act_group
            scores[l_idx] = group_score.cpu()
        return scores

    @classmethod
    def allocate_uniform(
        cls,
        scores_dict: Dict[int, torch.Tensor],
        model: PreTrainedModel,
        prune_ratio: float,
        min_kv_groups: int = 1,
    ) -> HeadAllocationPlan:
        """Allocate uniform KV-group pruning across all attention layers."""
        layers = _get_layers(model)
        keep_kv_groups: Dict[int, List[int]] = {}
        prune_kv_groups: Dict[int, List[int]] = {}
        keep_q_heads: Dict[int, List[int]] = {}
        keep_kv_heads: Dict[int, List[int]] = {}

        for l_idx, group_scores in scores_dict.items():
            attn = layers[l_idx].self_attn
            num_q, num_kv, _ = _get_head_geometry(model, attn)
            group_size = max(1, num_q // num_kv)
            n_prune = int(round(num_kv * prune_ratio))
            n_keep = max(min_kv_groups, num_kv - n_prune)
            n_keep = min(num_kv, n_keep)

            sorted_idx = torch.argsort(group_scores, descending=True).tolist()
            kept = sorted(sorted_idx[:n_keep])
            pruned = sorted(sorted_idx[n_keep:])

            keep_kv_groups[l_idx] = kept
            prune_kv_groups[l_idx] = pruned
            keep_kv_heads[l_idx] = kept
            q_list: List[int] = []
            for g in kept:
                q_list.extend(range(g * group_size, (g + 1) * group_size))
            keep_q_heads[l_idx] = q_list

        return HeadAllocationPlan(
            keep_kv_groups=keep_kv_groups,
            prune_kv_groups=prune_kv_groups,
            keep_q_heads=keep_q_heads,
            keep_kv_heads=keep_kv_heads,
            target_ratio=prune_ratio,
        )


class AttentionHeadSlicer:
    """Physically slices q_proj, k_proj, v_proj, and o_proj for GQA-aware head pruning."""

    @staticmethod
    def _expand_head_indices(head_indices: List[int], head_dim: int, device: torch.device) -> torch.Tensor:
        cols: List[int] = []
        for h in head_indices:
            cols.extend(range(h * head_dim, (h + 1) * head_dim))
        return torch.tensor(cols, dtype=torch.long, device=device)

    @classmethod
    def slice_attention(
        cls,
        attn: nn.Module,
        keep_q_heads: List[int],
        keep_kv_heads: List[int],
        head_dim: int,
    ) -> Dict[str, Any]:
        device = attn.q_proj.weight.device
        q_idx = cls._expand_head_indices(keep_q_heads, head_dim, device)
        kv_idx = cls._expand_head_indices(keep_kv_heads, head_dim, device)

        orig_params = sum(
            proj.weight.numel() for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
        )

        with torch.no_grad():
            attn.q_proj.weight = nn.Parameter(attn.q_proj.weight[q_idx, :].clone())
            attn.q_proj.out_features = len(q_idx)
            if attn.q_proj.bias is not None:
                attn.q_proj.bias = nn.Parameter(attn.q_proj.bias[q_idx].clone())

            attn.k_proj.weight = nn.Parameter(attn.k_proj.weight[kv_idx, :].clone())
            attn.k_proj.out_features = len(kv_idx)
            if attn.k_proj.bias is not None:
                attn.k_proj.bias = nn.Parameter(attn.k_proj.bias[kv_idx].clone())

            attn.v_proj.weight = nn.Parameter(attn.v_proj.weight[kv_idx, :].clone())
            attn.v_proj.out_features = len(kv_idx)
            if attn.v_proj.bias is not None:
                attn.v_proj.bias = nn.Parameter(attn.v_proj.bias[kv_idx].clone())

            attn.o_proj.weight = nn.Parameter(attn.o_proj.weight[:, q_idx].clone())
            attn.o_proj.in_features = len(q_idx)

        if hasattr(attn, "num_heads"):
            attn.num_heads = len(keep_q_heads)
        if hasattr(attn, "num_key_value_heads"):
            attn.num_key_value_heads = len(keep_kv_heads)
        if hasattr(attn, "num_key_value_groups") and len(keep_kv_heads) > 0:
            attn.num_key_value_groups = len(keep_q_heads) // len(keep_kv_heads)

        new_params = sum(
            proj.weight.numel() for proj in (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj)
        )
        return {
            "params_before": orig_params,
            "params_after": new_params,
            "params_removed": orig_params - new_params,
            "new_q_heads": len(keep_q_heads),
            "new_kv_heads": len(keep_kv_heads),
        }

    @classmethod
    def apply_plan(cls, model: PreTrainedModel, plan: HeadAllocationPlan) -> Dict[str, Any]:
        layers = _get_layers(model)
        total_removed = 0
        q_counts = set()
        kv_counts = set()

        for l_idx, keep_q in plan.keep_q_heads.items():
            attn = layers[l_idx].self_attn
            _, _, head_dim = _get_head_geometry(model, attn)
            keep_kv = plan.keep_kv_heads[l_idx]
            res = cls.slice_attention(attn, keep_q, keep_kv, head_dim)
            total_removed += res["params_removed"]
            q_counts.add(res["new_q_heads"])
            kv_counts.add(res["new_kv_heads"])

        if len(q_counts) == 1 and hasattr(model.config, "num_attention_heads"):
            model.config.num_attention_heads = next(iter(q_counts))
        if len(kv_counts) == 1 and hasattr(model.config, "num_key_value_heads"):
            model.config.num_key_value_heads = next(iter(kv_counts))

        return {
            "total_params_removed": total_removed,
            "is_uniform": len(q_counts) == 1 and len(kv_counts) == 1,
        }

    @classmethod
    def backup_attention_weights(cls, model: PreTrainedModel) -> Dict[str, Any]:
        layers = _get_layers(model)
        backup: Dict[str, Any] = {
            "_num_attention_heads": getattr(model.config, "num_attention_heads", None),
            "_num_key_value_heads": getattr(model.config, "num_key_value_heads", None),
        }
        for l_idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None or not all(hasattr(attn, p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")):
                continue
            backup[l_idx] = {
                "num_heads": getattr(attn, "num_heads", None),
                "num_key_value_heads": getattr(attn, "num_key_value_heads", None),
                "num_key_value_groups": getattr(attn, "num_key_value_groups", None),
                "q_w": attn.q_proj.weight.detach().cpu().clone(),
                "q_b": attn.q_proj.bias.detach().cpu().clone() if attn.q_proj.bias is not None else None,
                "k_w": attn.k_proj.weight.detach().cpu().clone(),
                "k_b": attn.k_proj.bias.detach().cpu().clone() if attn.k_proj.bias is not None else None,
                "v_w": attn.v_proj.weight.detach().cpu().clone(),
                "v_b": attn.v_proj.bias.detach().cpu().clone() if attn.v_proj.bias is not None else None,
                "o_w": attn.o_proj.weight.detach().cpu().clone(),
                "o_b": attn.o_proj.bias.detach().cpu().clone() if attn.o_proj.bias is not None else None,
            }
        return backup

    @classmethod
    def restore_attention_weights(cls, model: PreTrainedModel, backup: Dict[str, Any]) -> None:
        layers = _get_layers(model)
        for l_idx, layer in enumerate(layers):
            if l_idx not in backup:
                continue
            attn = getattr(layer, "self_attn", None)
            if attn is None or not all(hasattr(attn, p) for p in ("q_proj", "k_proj", "v_proj", "o_proj")):
                continue
            b = backup[l_idx]
            device = attn.q_proj.weight.device
            dtype = attn.q_proj.weight.dtype
            with torch.no_grad():
                for name, mod in (("q", attn.q_proj), ("k", attn.k_proj), ("v", attn.v_proj), ("o", attn.o_proj)):
                    w = b[f"{name}_w"].to(device=device, dtype=dtype)
                    mod.weight = nn.Parameter(w)
                    mod.out_features, mod.in_features = w.shape[0], w.shape[1]
                    bias_t = b[f"{name}_b"]
                    mod.bias = nn.Parameter(bias_t.to(device=device, dtype=dtype)) if bias_t is not None else None
            if b["num_heads"] is not None and hasattr(attn, "num_heads"):
                attn.num_heads = b["num_heads"]
            if b["num_key_value_heads"] is not None and hasattr(attn, "num_key_value_heads"):
                attn.num_key_value_heads = b["num_key_value_heads"]
            if b["num_key_value_groups"] is not None and hasattr(attn, "num_key_value_groups"):
                attn.num_key_value_groups = b["num_key_value_groups"]

        if backup.get("_num_attention_heads") is not None and hasattr(model.config, "num_attention_heads"):
            model.config.num_attention_heads = backup["_num_attention_heads"]
        if backup.get("_num_key_value_heads") is not None and hasattr(model.config, "num_key_value_heads"):
            model.config.num_key_value_heads = backup["_num_key_value_heads"]
