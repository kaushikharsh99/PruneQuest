"""
Compatibility wrapper delegating to unified CheckpointExporter.
"""

from typing import Dict, Any
from transformers import PreTrainedModel, PreTrainedTokenizer

from prunequest.export.checkpoint import CheckpointExporter as UnifiedCheckpointExporter


class CheckpointExporter:
    """
    Exports physical model weights in safetensors format and records provenance.
    """

    @classmethod
    def export(
        cls,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        output_dir: str,
        checkpoint_name: str,
        metadata: Dict[str, Any],
    ) -> str:
        return UnifiedCheckpointExporter.export_model(
            model=model,
            tokenizer=tokenizer,
            output_dir=output_dir,
            checkpoint_name=checkpoint_name,
            metadata=metadata,
        )
