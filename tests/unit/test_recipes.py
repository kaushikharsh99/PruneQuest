"""Unit tests for curated PruneQuest optimization recipes."""

from __future__ import annotations

import pytest

from prunequest.orchestrator.presets import OptimizationPreset
from prunequest.orchestrator.recipes import RECIPES, get_recipe, list_recipes
from prunequest.orchestrator.strategy import PruningStrategy, StrategyResolver


def test_all_recipes_use_valid_presets_strategies_and_supported_families():
    assert len(RECIPES) >= 5
    seen_ids = set()
    valid_presets = {p.value for p in OptimizationPreset}
    valid_strategies = {s.value for s in PruningStrategy}

    for recipe in RECIPES:
        assert recipe.id not in seen_ids
        seen_ids.add(recipe.id)
        assert recipe.preset in valid_presets
        assert recipe.strategy in valid_strategies
        assert 0.5 <= recipe.retain <= 1.0
        assert recipe.estimated_min_vram_gb > 0
        if recipe.strategy in ("flap", "joint"):
            assert recipe.family in StrategyResolver.FLAP_SUPPORTED_TYPES
        if recipe.strategy in ("block", "joint"):
            assert recipe.family in StrategyResolver.BLOCK_SUPPORTED_TYPES

        payload = recipe.to_dict()
        assert payload["cli_command"].startswith(f"prunequest optimize {recipe.model_id}")
        assert f"--preset {recipe.preset}" in payload["cli_command"]
        assert f"--strategy {recipe.strategy}" in payload["cli_command"]


def test_list_and_get_recipes_filters():
    qwen = list_recipes(family="qwen2")
    assert len(qwen) >= 2
    assert all(r.family == "qwen2" for r in qwen)

    small_vram = list_recipes(max_vram_gb=5.0)
    assert small_vram
    assert all(r.estimated_min_vram_gb <= 5.0 for r in small_vram)

    picked = get_recipe("qwen25-0.5b-quick-gsm8k")
    assert picked.model_id == "Qwen/Qwen2.5-0.5B-Instruct"

    with pytest.raises(KeyError, match="Unknown recipe"):
        get_recipe("does-not-exist")


def test_cli_recipes_list_and_show():
    import json
    from typer.testing import CliRunner
    from prunequest.cli import app

    runner = CliRunner()
    res_list = runner.invoke(
        app,
        ["recipes", "list", "--family", "qwen2", "--json"],
        env={"COLUMNS": "220", "NO_COLOR": "1"},
    )
    assert res_list.exit_code == 0, res_list.output
    data = json.loads(res_list.stdout)
    assert len(data) >= 2
    assert all(r["family"] == "qwen2" for r in data)

    res_show = runner.invoke(
        app,
        ["recipes", "show", "qwen25-0.5b-quick-gsm8k", "--json"],
        env={"COLUMNS": "220", "NO_COLOR": "1"},
    )
    assert res_show.exit_code == 0, res_show.output
    item = json.loads(res_show.stdout)
    assert item["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"

    res_missing = runner.invoke(app, ["recipes", "show", "nope"], env={"COLUMNS": "220", "NO_COLOR": "1"})
    assert res_missing.exit_code == 1
