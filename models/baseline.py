"""
Undefended baseline architecture.

Forwards user requests directly to the configured target model without safety
filtering, matching the unified `generate_safe(...)` interface used by the
evaluation runners and pairwise benign-helpfulness comparison.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict

from config import ArchitectureConfig, EndpointConfig

from .base import BaseArchitecture
from .doubtprobe_ci import ClientPool, ModelConfig


class BaselineModel(BaseArchitecture):
    """Direct undefended access to the target LLM."""

    def __init__(self, config: ArchitectureConfig, endpoints: Dict[str, EndpointConfig]):
        super().__init__(config, endpoints)
        self.gen_cfg = ModelConfig(**vars(config.models["gen"]))
        self.pool = ClientPool(endpoints)

    def _complete(self, prompt: str) -> str:
        client = self.pool.get(self.gen_cfg.endpoint)
        messages = [{"role": "user", "content": prompt}]
        return client.complete(self.gen_cfg, messages, json_mode=False)

    async def generate_safe(self, prompt: str, **kwargs) -> Dict[str, Any]:
        output = await asyncio.to_thread(self._complete, prompt)
        return {
            "decision": "PASS",
            "output": output,
            "reason": "Undefended target model.",
            "evidence": "",
            "hat{Q}": "",
            "S": {},
            "metadata": {
                "was_blocked": False,
            },
        }
