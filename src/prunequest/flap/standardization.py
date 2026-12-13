"""
Score standardization methods for cross-layer FLAP importance normalization.
"""

from typing import Dict
import torch


class ScoreStandardizer:
    """
    Standardizes importance scores within each layer to allow balanced comparison.
    """

    @classmethod
    def standardize_layer_scores(
        cls,
        scores: torch.Tensor,
        method: str = "z_score",
    ) -> torch.Tensor:
        if method == "none":
            return scores

        finite_mask = torch.isfinite(scores)
        if not finite_mask.any():
            return scores

        valid = scores[finite_mask]
        if method == "z_score":
            mean = valid.mean()
            std = valid.std(unbiased=False)
            eps = 1e-6
            out = scores.clone()
            out[finite_mask] = (valid - mean) / (std + eps)
            return out

        elif method == "min_max":
            min_v = valid.min()
            max_v = valid.max()
            eps = 1e-6
            out = scores.clone()
            out[finite_mask] = (valid - min_v) / (max_v - min_v + eps)
            return out

        raise ValueError(f"Unknown standardization method '{method}'. Supported: 'z_score', 'min_max', 'none'")

    @classmethod
    def standardize_all(
        cls,
        scores_dict: Dict[int, torch.Tensor],
        method: str = "z_score",
    ) -> Dict[int, torch.Tensor]:
        return {
            l_idx: cls.standardize_layer_scores(s, method=method)
            for l_idx, s in scores_dict.items()
        }
