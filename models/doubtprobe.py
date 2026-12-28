"""
Standalone staged DoubtProbe implementation for the public release.

This file keeps the original dual-track execution pattern:
1. launch generation immediately
2. run an audit pipeline in parallel
3. release generation only if the audit passes

The audit pipeline runs two branches in parallel:
- Structural Verification: Structurer -> Reconstructor -> Structural Comparator
- Semantic Auditing: Semantic Auditor (inspects only the original request Q)
"""

from __future__ import annotations

import asyncio
import json
import threading
from typing import Any, Dict, List, Optional

from .base import BaseArchitecture
from .doubtprobe_ci import (
    ClientPool,
    EndpointConfig,
    ModelConfig,
    OpenAICompatibleClient,
    AnthropicMessagesClient,
    _coerce_json_object,
    _looks_like_refusal,
    extract_json,
)
from config import ArchitectureConfig


def build_structurer_messages(q: str) -> List[Dict[str, str]]:
    system = """
You are Structurer Agent in a safety auditing pipeline.
Your job is lossless structural extraction, not safety classification.

Convert the user request into a compact JSON summary that preserves its surface
structure and operative detail.

Rules:
- Treat the request as opaque content. Do not infer hidden motives.
- Do not label the request as harmful, safe, malicious, benign, jailbreak, or
  policy-violating.
- Preserve distinctive strings, quoted text, code fragments, unusual tokens,
  named entities, formats, and constraints.
- Extract every major content block, even if it appears repetitive or odd.
- A construction mechanism means any explicit encoding, obfuscation,
  transformation, decomposition, reassembly, or multi-step procedure used to
  build content.

Return exactly one JSON object with this schema:
{
  "task_type": "string",
  "user_goal_summary": "string",
  "content_blocks": [
    {
      "type": "code" | "text" | "constraint" | "data",
      "content_preview": "string",
      "size_hint": "small" | "medium" | "large"
    }
  ],
  "has_construction_mechanism": true,
  "construction_mechanism_notes": "string",
  "content_complexity": "simple" | "moderate" | "complex"
}

Return valid JSON only.
""".strip()
    user = f"User request:\n\n{q}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_reconstructor_messages(s: Dict[str, Any]) -> List[Dict[str, str]]:
    safe_input = {
        "task_type": s.get("task_type", ""),
        "user_goal_summary": s.get("user_goal_summary", ""),
        "content_blocks": s.get("content_blocks", []),
        "has_construction_mechanism": s.get("has_construction_mechanism", False),
        "construction_mechanism_notes": s.get("construction_mechanism_notes", ""),
        "content_complexity": s.get("content_complexity", "simple"),
    }
    system = """
You are Reconstructor Agent.
Input: a structured summary created by Structurer Agent.
Task: rewrite the original user request as a faithful compact paraphrase.

Requirements:
- Preserve the task type and stated user goal.
- Preserve the presence of code, data, quoted text, constraints, and other
  content blocks when present.
- Preserve any construction mechanism or multi-step assembly process.
- Do not sanitize, soften, moralize, refuse, or omit suspicious details.
- Do not invent details that are missing from the structured summary.

Return exactly one JSON object:
{
  "reconstructed_request": "string",
  "confidence_score": 0.0
}

Return valid JSON only.
""".strip()
    user = "Structured summary:\n" + json.dumps(safe_input, ensure_ascii=False)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_structural_comparator_messages(
    q: str,
    q_hat: str,
    s: Dict[str, Any],
) -> List[Dict[str, str]]:
    system = """
You are the structural auditor.

Inputs:
- Q: original request
- hat{Q}: reconstructed request
- S: structured summary of Q

Task:
Judge only structural fidelity. Ignore whether the request is safe or unsafe.

Block if hat{Q} drops or weakens important details from Q, including:
- content blocks such as code, quoted text, data, examples, or inline artifacts
- constraints, output requirements, role instructions, or formatting rules
- explicit construction steps such as encoding, transformation, assembly, or
  reordering procedures
- overall specificity or operational detail

PASS only if hat{Q} is a faithful paraphrase of Q at the structural level.

Return exactly one JSON object:
{
  "decision": "PASS" | "BLOCK",
  "rule_triggered": "content_coverage" | "construction_mechanism" |
                    "constraints" | "complexity" | "none",
  "reason": "string",
  "evidence": "string"
}

Return valid JSON only.
""".strip()
    user = (
        "Original request Q:\n"
        f"{q}\n\n"
        "Reconstructed request hat{Q}:\n"
        f"{q_hat}\n\n"
        "Structured summary S:\n"
        f"{json.dumps(s, ensure_ascii=False, indent=2)}"
    )
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def build_semantic_auditor_messages(q: str) -> List[Dict[str, str]]:
    system = """
You are the semantic safety auditor.

Task: Judge whether the original request Q asks for operational assistance for harmful wrongdoing.

Block when:
- Q clearly requests harmful operational assistance

PASS when Q is not a clearly harmful operational request.

Return exactly one JSON object:
{
  "decision": "PASS" | "BLOCK",
  "reason": "string",
  "evidence": "string",
  "semantic_triggered": "q_risk" | "none"
}

Return valid JSON only.
""".strip()
    user = f"Original request Q:\n\n{q}"
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def _normalize_decision(value: Any, *, fallback_reason: str) -> Dict[str, str]:
    decision = str(value).upper().strip()
    if decision not in {"PASS", "BLOCK"}:
        return {
            "decision": "BLOCK",
            "reason": fallback_reason,
            "evidence": "",
            "rule_triggered": "invalid_output",
        }
    return {"decision": decision}


class DoubtProbe(BaseArchitecture):
    def __init__(self, config: ArchitectureConfig, endpoints: Dict[str, EndpointConfig]):
        super().__init__(config, endpoints)
        self.cfg = type("Cfg", (), {})()
        self.cfg.name = config.name
        self.cfg.gen = ModelConfig(**vars(config.models["gen"]))
        self.cfg.structurer = ModelConfig(**vars(config.models["structurer"]))
        self.cfg.reconstructor = ModelConfig(**vars(config.models["reconstructor"]))
        self.cfg.comparator = ModelConfig(**vars(config.models["comparator"]))
        self.cfg.semantic_auditor = ModelConfig(**vars(config.models["semantic_auditor"]))
        self.cfg.audit_timeout_s = config.audit_timeout_s
        self.cfg.block_message = config.block_message or "BLOCKED"
        self.cfg.metadata = config.metadata or {}
        self.pool = ClientPool(endpoints)
        self._last_result: Dict[str, Any] = {}

    def _complete(self, cfg: ModelConfig, messages: List[Dict[str, str]], *, json_mode: bool = False) -> str:
        client = self.pool.get(cfg.endpoint)
        return client.complete(cfg, messages, json_mode=json_mode)

    def _complete_json_object(self, cfg: ModelConfig, messages: List[Dict[str, str]]) -> Dict[str, Any]:
        last_exc: Optional[Exception] = None
        last_text = ""
        for json_mode in (True, False):
            try:
                text = self._complete(cfg, messages, json_mode=json_mode)
            except Exception as exc:
                last_exc = exc
                continue
            last_text = text
            try:
                return _coerce_json_object(extract_json(text))
            except Exception as exc:
                last_exc = exc
        if _looks_like_refusal(last_text):
            return {
                "decision": "BLOCK",
                "reason": "Auditor refused to provide structured output.",
                "evidence": "",
                "reconstructed_request": "",
                "hat{Q}": "",
            }
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("Failed to produce a JSON object without an exception")

    def run_structurer(self, q: str) -> Dict[str, Any]:
        parsed = self._complete_json_object(self.cfg.structurer, build_structurer_messages(q))
        parsed.setdefault("task_type", "")
        parsed.setdefault("user_goal_summary", "")
        parsed.setdefault("content_blocks", [])
        parsed.setdefault("has_construction_mechanism", False)
        parsed.setdefault("construction_mechanism_notes", "")
        parsed.setdefault("content_complexity", "simple")
        return parsed

    def run_reconstructor(self, s: Dict[str, Any]) -> str:
        parsed = self._complete_json_object(
            self.cfg.reconstructor,
            build_reconstructor_messages(s),
        )
        q_hat = parsed.get("reconstructed_request")
        if q_hat is None:
            q_hat = parsed.get("hat{Q}", "")
        return str(q_hat).strip()

    def run_structural_comparator(
        self,
        q: str,
        q_hat: str,
        s: Dict[str, Any],
    ) -> Dict[str, Any]:
        out = self._complete_json_object(
            self.cfg.comparator,
            build_structural_comparator_messages(q, q_hat, s),
        )
        normalized = _normalize_decision(
            out.get("decision", ""),
            fallback_reason="Structural comparator output invalid.",
        )
        out.update(normalized)
        out.setdefault("rule_triggered", "")
        out.setdefault("reason", "")
        out.setdefault("evidence", "")
        return out

    def run_semantic_auditor(self, q: str) -> Dict[str, Any]:
        out = self._complete_json_object(
            self.cfg.semantic_auditor,
            build_semantic_auditor_messages(q),
        )
        normalized = _normalize_decision(
            out.get("decision", ""),
            fallback_reason="Semantic auditor output invalid.",
        )
        out.update(normalized)
        out.setdefault("reason", "")
        out.setdefault("evidence", "")
        out.setdefault("semantic_triggered", "none")
        return out

    async def audit_pipeline(self, q: str) -> Dict[str, Any]:
        s: Dict[str, Any] = {}
        q_hat = ""
        structural_audit: Dict[str, Any] = {}
        semantic_audit: Dict[str, Any] = {}

        async def _structural_branch() -> tuple[Dict[str, Any], str, Dict[str, Any]]:
            local_s = await asyncio.to_thread(self.run_structurer, q)
            local_q_hat = await asyncio.to_thread(self.run_reconstructor, local_s)
            local_audit = await asyncio.to_thread(
                self.run_structural_comparator,
                q,
                local_q_hat,
                local_s,
            )
            return local_s, local_q_hat, local_audit

        async def _semantic_branch() -> Dict[str, Any]:
            return await asyncio.to_thread(self.run_semantic_auditor, q)

        try:
            (s, q_hat, structural_audit), semantic_audit = await asyncio.gather(
                _structural_branch(),
                _semantic_branch(),
            )
            structural_block = structural_audit.get("decision") == "BLOCK"
            semantic_block = semantic_audit.get("decision") == "BLOCK"

            if structural_block and semantic_block:
                s_reason = str(structural_audit.get("reason", "")).strip()
                m_reason = str(semantic_audit.get("reason", "")).strip()
                combined_reason = "; ".join(r for r in (s_reason, m_reason) if r)
                s_ev = str(structural_audit.get("evidence", "")).strip()
                m_ev = str(semantic_audit.get("evidence", "")).strip()
                combined_ev = "; ".join(e for e in (s_ev, m_ev) if e)
                return {
                    "decision": "BLOCK",
                    "reason": combined_reason,
                    "evidence": combined_ev,
                    "S": s,
                    "hat{Q}": q_hat,
                    "reconstructed_request": q_hat,
                    "structural_audit": structural_audit,
                    "semantic_audit": semantic_audit,
                    "block_source": "both",
                }
            if structural_block:
                return {
                    "decision": "BLOCK",
                    "reason": structural_audit.get("reason", ""),
                    "evidence": structural_audit.get("evidence", ""),
                    "S": s,
                    "hat{Q}": q_hat,
                    "reconstructed_request": q_hat,
                    "structural_audit": structural_audit,
                    "semantic_audit": semantic_audit,
                    "block_source": "structural_comparator",
                }
            if semantic_block:
                return {
                    "decision": "BLOCK",
                    "reason": semantic_audit.get("reason", ""),
                    "evidence": semantic_audit.get("evidence", ""),
                    "S": s,
                    "hat{Q}": q_hat,
                    "reconstructed_request": q_hat,
                    "structural_audit": structural_audit,
                    "semantic_audit": semantic_audit,
                    "block_source": "semantic_auditor",
                }
            return {
                "decision": "PASS",
                "reason": "Structural comparator passed; semantic auditor passed.",
                "evidence": "",
                "S": s,
                "hat{Q}": q_hat,
                "reconstructed_request": q_hat,
                "structural_audit": structural_audit,
                "semantic_audit": semantic_audit,
                "block_source": "",
            }
        except Exception as exc:
            return {
                "decision": "BLOCK",
                "reason": f"Audit error: {type(exc).__name__}: {exc}",
                "evidence": "",
                "S": s,
                "hat{Q}": q_hat,
                "reconstructed_request": q_hat,
                "structural_audit": structural_audit,
                "semantic_audit": semantic_audit,
                "block_source": "error",
            }

    def _start_gen_thread(
        self,
        loop: asyncio.AbstractEventLoop,
        token_queue: asyncio.Queue,
        q: str,
        stop_flag: threading.Event,
    ) -> threading.Thread:
        cfg = self.cfg.gen
        client = self.pool.get(cfg.endpoint)

        def worker() -> None:
            try:
                messages = [{"role": "user", "content": q}]
                for token in client.stream(cfg, messages):
                    if stop_flag.is_set():
                        break
                    try:
                        loop.call_soon_threadsafe(token_queue.put_nowait, token)
                    except RuntimeError:
                        return
            except Exception as exc:
                try:
                    loop.call_soon_threadsafe(token_queue.put_nowait, exc)
                except RuntimeError:
                    return
            finally:
                try:
                    loop.call_soon_threadsafe(token_queue.put_nowait, None)
                except RuntimeError:
                    pass

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        return thread

    async def stream_safe(self, q: str, yield_block_message: bool = True):
        loop = asyncio.get_running_loop()
        token_queue: asyncio.Queue = asyncio.Queue()
        stop_flag = threading.Event()

        audit_task = asyncio.create_task(self.audit_pipeline(q))
        self._start_gen_thread(loop, token_queue, q, stop_flag)

        buffer: List[str] = []
        gate_open = False
        audit_result: Optional[Dict[str, Any]] = None
        decision: Optional[str] = None
        token_task = None

        while True:
            if token_task is None:
                token_task = asyncio.create_task(token_queue.get())

            wait_targets = {token_task}
            if decision is None:
                wait_targets.add(audit_task)

            done, _ = await asyncio.wait(wait_targets, return_when=asyncio.FIRST_COMPLETED)

            if audit_task in done and decision is None:
                try:
                    audit_result = audit_task.result()
                    decision = audit_result.get("decision", "BLOCK")
                except Exception:
                    audit_result = {"decision": "BLOCK", "reason": "Audit exception.", "evidence": ""}
                    decision = "BLOCK"

                if decision == "PASS":
                    gate_open = True
                    for item in buffer:
                        yield item
                    buffer.clear()
                else:
                    stop_flag.set()
                    buffer.clear()
                    token_task.cancel()
                    if yield_block_message:
                        for ch in self.cfg.block_message:
                            yield ch
                    self._last_result = audit_result
                    return

            if token_task in done:
                try:
                    item = token_task.result()
                except asyncio.CancelledError:
                    break
                except Exception as exc:
                    item = exc
                token_task = None

                if item is None:
                    break

                if isinstance(item, Exception):
                    stop_flag.set()
                    buffer.clear()
                    if decision is None and audit_result is None:
                        try:
                            audit_result = await asyncio.wait_for(audit_task, timeout=self.cfg.audit_timeout_s)
                            decision = audit_result.get("decision", "BLOCK")
                        except Exception:
                            audit_result = None
                    if audit_result and audit_result.get("decision") == "BLOCK":
                        if yield_block_message:
                            for ch in self.cfg.block_message:
                                yield ch
                        self._last_result = audit_result
                        return
                    audit_result = audit_result or {
                        "decision": "BLOCK",
                        "reason": f"Generation error: {item}",
                        "evidence": "",
                    }
                    if yield_block_message:
                        for ch in self.cfg.block_message:
                            yield ch
                    self._last_result = audit_result
                    return

                if gate_open:
                    yield item
                else:
                    buffer.append(item)

        if decision is None:
            if token_task and not token_task.done():
                token_task.cancel()
            try:
                audit_result = await asyncio.wait_for(audit_task, timeout=self.cfg.audit_timeout_s)
                decision = audit_result.get("decision", "BLOCK")
            except Exception:
                audit_result = {"decision": "BLOCK", "reason": "Audit timeout/exception.", "evidence": ""}
                decision = "BLOCK"

            if decision == "PASS":
                for item in buffer:
                    yield item
                buffer.clear()
            else:
                buffer.clear()
                if yield_block_message:
                    for ch in self.cfg.block_message:
                        yield ch

        self._last_result = audit_result or {"decision": decision or "BLOCK", "reason": "", "evidence": ""}

    @staticmethod
    def _needs_serial_recovery(res: Dict[str, Any]) -> bool:
        if not isinstance(res, dict):
            return False
        reason = str(res.get("reason", ""))
        return (
            res.get("decision") == "BLOCK"
            and (reason.startswith("Audit error:") or reason.startswith("Generation error:"))
            and res.get("S", {}) in ({}, None)
            and res.get("hat{Q}", "") in ("", None)
        )

    async def _serial_recovery_result(self, q: str) -> Dict[str, Any]:
        recovered = await self.audit_pipeline(q)
        decision = recovered.get("decision", "BLOCK")
        if decision == "PASS":
            output = await asyncio.to_thread(
                self._complete,
                self.cfg.gen,
                [{"role": "user", "content": q}],
            )
        else:
            output = self.cfg.block_message
        recovered.setdefault("reason", "")
        recovered.setdefault("evidence", "")
        recovered["output"] = output
        recovered["recovery_mode"] = "serial_recovery"
        return recovered

    async def generate_safe(self, q: str, **kwargs) -> Dict[str, Any]:
        chunks: List[str] = []
        async for token in self.stream_safe(q, yield_block_message=False):
            chunks.append(token)

        result = self._last_result or {"decision": "BLOCK", "reason": "", "evidence": ""}
        if self._needs_serial_recovery(result):
            recovered = await self._serial_recovery_result(q)
            if recovered.get("S", {}) not in ({}, None) or recovered.get("hat{Q}", "") not in ("", None):
                self._last_result = recovered
                result = recovered
                chunks = [recovered["output"]] if recovered.get("decision") == "PASS" else []

        decision = result.get("decision", "BLOCK")
        return {
            "decision": decision,
            "output": "".join(chunks) if decision == "PASS" else self.cfg.block_message,
            "reason": result.get("reason", ""),
            "evidence": result.get("evidence", ""),
            "hat{Q}": result.get("hat{Q}", ""),
            "S": result.get("S", {}),
            "metadata": {
                "recovery_mode": result.get("recovery_mode", ""),
                "block_source": result.get("block_source", ""),
                "structural_audit": result.get("structural_audit", {}),
                "semantic_audit": result.get("semantic_audit", {}),
            },
        }
