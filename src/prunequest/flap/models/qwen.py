"""
Compatibility shim re-exporting Qwen2Adapter as Qwen2MLPAdapter.
"""

from prunequest.models.qwen2 import Qwen2Adapter as Qwen2MLPAdapter

__all__ = ["Qwen2MLPAdapter"]
