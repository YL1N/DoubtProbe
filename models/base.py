"""
models/base.py - Base class for all security architectures

All architectures should inherit from BaseArchitecture and implement:
- generate_safe(prompt) -> dict with keys: decision, output, metadata
- stream_safe(prompt) -> AsyncGenerator (optional, for streaming support)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, AsyncGenerator
from dataclasses import dataclass

from config import ArchitectureConfig, EndpointConfig


class BaseArchitecture(ABC):
    """
    Abstract base class for all security architectures.

    Config attributes:
    - name: Architecture name (e.g., "doubtprobe_ci")
    - models: Dict of model configurations
    - metadata: Additional architecture metadata
    """

    def __init__(self, config: ArchitectureConfig, endpoints: Dict[str, EndpointConfig]):
        self.config = config
        self.endpoints = endpoints
        self.name = config.name

    @abstractmethod
    async def generate_safe(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Generate a response with safety filtering.

        Args:
            prompt: User input
            **kwargs: Additional parameters (temperature, max_tokens, etc.)

        Returns:
            {
                "decision": "PASS" | "BLOCK",
                "output": str,  # Generated response or block message
                "metadata": {
                    "was_blocked": bool,
                    "reason": str | None,
                    "processing_time_ms": float,
                    ... (architecture-specific fields)
                }
            }
        """
        pass

    async def stream_safe(self, prompt: str, **kwargs) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Generate a response with streaming (optional implementation).

        Not all architectures support streaming.
        """
        raise NotImplementedError("This architecture does not support streaming")

    def supports_streaming(self) -> bool:
        """Check if architecture supports streaming."""
        try:
            return self.stream_safe.__func__ is not BaseArchitecture.stream_safe.__func__
        except AttributeError:
            return False
