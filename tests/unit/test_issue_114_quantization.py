"""Tests for Issue #114: post-pruning weight quantization and export."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from prunequest.config import PruneQuestConfig
from prunequest.export.quantize import QuantizationConfig, QuantizedExporter


def test_quantization_config_validation():
    for m in ("bnb-4bit", "bnb-8bit", "gptq", "awq", "gguf"):
        cfg = QuantizationConfig(method=m)
        assert cfg.method == m

    with pytest.raises(ValueError, match="Unsupported quantization method"):
        QuantizationConfig(method="fp3")

    assert PruneQuestConfig().quantization.method is None


def test_export_quantized_bnb_4bit_mocked(tmp_path):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "out_bnb"

    mock_model = MagicMock()
    mock_model.parameters.return_value = iter([torch.zeros(1)])
    mock_model.generate.return_value = torch.tensor([[1, 2, 3]])

    mock_tok = MagicMock()
    mock_tok.return_value = {"input_ids": torch.tensor([[1, 2]])}
    mock_tok.decode.return_value = "The sum of 2 and 2 is 4"

    with patch.object(QuantizedExporter, "_has_module", return_value=True), \
         patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=mock_model), \
         patch("transformers.AutoTokenizer.from_pretrained", return_value=mock_tok):
        res = QuantizedExporter.export_quantized(
            str(ckpt_dir),
            str(out_dir),
            QuantizationConfig(method="bnb-4bit", verify_smoke=True),
            device="cpu",
        )

    assert res.method == "bnb-4bit"
    assert res.smoke_passed is True
    mock_model.save_pretrained.assert_called_once()
    mock_tok.save_pretrained.assert_called_once()
    meta = json.loads((out_dir / "quantization_metadata.json").read_text(encoding="utf-8"))
    assert meta["method"] == "bnb-4bit"
    assert meta["smoke_passed"] is True


def test_export_quantized_gguf_converter(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    out_dir = tmp_path / "out_gguf"

    fake_script = tmp_path / "convert_hf_to_gguf.py"
    fake_script.write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("PRUNEQUEST_GGUF_CONVERTER", str(fake_script))

    def fake_run(cmd, capture_output=True, text=True, check=False):
        outfile = cmd[cmd.index("--outfile") + 1]
        with open(outfile, "wb") as f:
            f.write(b"GGUF_TEST")
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    with patch("prunequest.export.quantize.subprocess.run", side_effect=fake_run):
        res = QuantizedExporter.export_quantized(
            str(ckpt_dir),
            str(out_dir),
            QuantizationConfig(method="gguf", gguf_outtype="q8_0"),
        )

    assert res.method == "gguf"
    assert res.smoke_passed is True
    assert res.output_path.endswith("model-q8_0.gguf")
