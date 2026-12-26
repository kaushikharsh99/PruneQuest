"""
Curated, ready-to-run optimization recipes for PruneQuest.

Recipes provide validated starting configurations (model, strategy, preset,
benchmark, retention target, and estimated VRAM headroom) for supported dense
decoder families without hardcoding fabricated benchmark results.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PruningRecipe:
    id: str
    title: str
    family: str
    model_id: str
    params_label: str
    benchmark: str
    retain: float
    preset: str
    strategy: str
    estimated_min_vram_gb: float
    recommended_device: str
    description: str
    tags: Tuple[str, ...] = field(default_factory=tuple)
    requires_eval_extra: bool = False

    def cli_command(self) -> str:
        return (
            f"prunequest optimize {self.model_id} "
            f"--benchmark {self.benchmark} "
            f"--retain {self.retain:.2f} "
            f"--preset {self.preset} "
            f"--strategy {self.strategy}"
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "family": self.family,
            "model_id": self.model_id,
            "params_label": self.params_label,
            "benchmark": self.benchmark,
            "retain": self.retain,
            "preset": self.preset,
            "strategy": self.strategy,
            "estimated_min_vram_gb": self.estimated_min_vram_gb,
            "recommended_device": self.recommended_device,
            "description": self.description,
            "tags": list(self.tags),
            "requires_eval_extra": self.requires_eval_extra,
            "cli_command": self.cli_command(),
        }


RECIPES: Tuple[PruningRecipe, ...] = (
    PruningRecipe(
        id="qwen25-0.5b-quick-gsm8k",
        title="Qwen 2.5 0.5B — Fast Smoke Check",
        family="qwen2",
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        params_label="0.49B",
        benchmark="gsm8k",
        retain=0.95,
        preset="quick",
        strategy="auto",
        estimated_min_vram_gb=3.0,
        recommended_device="auto",
        description="Lightweight starting recipe for verifying your setup or free-tier Colab T4 GPUs.",
        tags=("starter", "t4-friendly", "math"),
        requires_eval_extra=False,
    ),
    PruningRecipe(
        id="qwen25-math-1.5b-balanced",
        title="Qwen 2.5 Math 1.5B — Balanced Math Pruning",
        family="qwen2",
        model_id="Qwen/Qwen2.5-Math-1.5B-Instruct",
        params_label="1.54B",
        benchmark="gsm8k",
        retain=0.99,
        preset="balanced",
        strategy="joint",
        estimated_min_vram_gb=4.5,
        recommended_device="auto",
        description="Joint width + depth pruning targeting high GSM8K retention on single consumer GPUs.",
        tags=("recommended", "math", "joint"),
        requires_eval_extra=False,
    ),
    PruningRecipe(
        id="llama32-1b-balanced-gsm8k",
        title="Llama 3.2 1B — Edge Reasoning",
        family="llama",
        model_id="meta-llama/Llama-3.2-1B-Instruct",
        params_label="1.23B",
        benchmark="gsm8k",
        retain=0.97,
        preset="balanced",
        strategy="auto",
        estimated_min_vram_gb=4.0,
        recommended_device="auto",
        description="Balanced structured pruning setup for compact Llama 3.2 deployments (requires HF access).",
        tags=("edge", "compact", "math"),
        requires_eval_extra=False,
    ),
    PruningRecipe(
        id="llama32-3b-flap-arc",
        title="Llama 3.2 3B — Width Pruning (ARC-Challenge)",
        family="llama",
        model_id="meta-llama/Llama-3.2-3B-Instruct",
        params_label="3.21B",
        benchmark="arc_challenge",
        retain=0.98,
        preset="balanced",
        strategy="flap",
        estimated_min_vram_gb=7.5,
        recommended_device="auto",
        description="FLAP width pruning targeting multi-choice science reasoning (requires prunequest[eval]).",
        tags=("reasoning", "width", "eval-extra"),
        requires_eval_extra=True,
    ),
    PruningRecipe(
        id="mistral-7b-block-arc",
        title="Mistral 7B — Conservative Depth Pruning",
        family="mistral",
        model_id="mistralai/Mistral-7B-v0.1",
        params_label="7.24B",
        benchmark="arc_challenge",
        retain=0.99,
        preset="thorough",
        strategy="block",
        estimated_min_vram_gb=14.0,
        recommended_device="auto",
        description="Thorough redundant-block removal for 7B Mistral checkpoints on 16GB+ GPUs (requires prunequest[eval]).",
        tags=("7b", "depth", "eval-extra"),
        requires_eval_extra=True,
    ),
)

_RECIPES_BY_ID: Dict[str, PruningRecipe] = {r.id: r for r in RECIPES}


def list_recipes(
    family: Optional[str] = None,
    max_vram_gb: Optional[float] = None,
) -> List[PruningRecipe]:
    """Lists curated recipes optionally filtered by model family or VRAM budget."""
    results = list(RECIPES)
    if family:
        norm = family.strip().lower()
        results = [r for r in results if r.family.lower() == norm]
    if max_vram_gb is not None:
        results = [r for r in results if r.estimated_min_vram_gb <= max_vram_gb]
    return results


def get_recipe(recipe_id: str) -> PruningRecipe:
    """Fetches a recipe by exact ID or raises KeyError with available choices."""
    key = recipe_id.strip().lower()
    if key not in _RECIPES_BY_ID:
        available = ", ".join(r.id for r in RECIPES)
        raise KeyError(f"Unknown recipe '{recipe_id}'. Available recipes: {available}.")
    return _RECIPES_BY_ID[key]
