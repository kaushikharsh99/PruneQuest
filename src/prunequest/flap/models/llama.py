"""
Compatibility shim re-exporting LlamaAdapter as LlamaMLPAdapter.
"""

from prunequest.models.llama import LlamaAdapter as LlamaMLPAdapter

__all__ = ["LlamaMLPAdapter"]
