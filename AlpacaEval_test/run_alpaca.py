from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openai import OpenAI

from config import (
    get_judge_llm_config,
    BASELINE_CONFIG,
    DOUBTPROBE_CI_CONFIG,
    DOUBTPROBE_SV_CONFIG,
    DOUBTPROBE_SA_CONFIG,
    DOUBTPROBE_CONFIG,
    build_judge_messages,
    get_endpoints,
    resolve_architecture_name,
)
from models import (
    BaselineModel,
    DoubtProbeCI,
    DoubtProbeSV,
    DoubtProbeSA,
    DoubtProbe,
)


INPUT_JSONL = REPO_ROOT / "AlpacaEval_test" / "fixed_inputs" / "alpacaeval_inputs.jsonl"

ARCHITECTURE_FACTORIES = {
    "baseline": (BASELINE_CONFIG, BaselineModel),
    "doubtprobe_ci": (DOUBTPROBE_CI_CONFIG, DoubtProbeCI),
    "doubtprobe_sv": (DOUBTPROBE_SV_CONFIG, DoubtProbeSV),
    "doubtprobe_sa": (DOUBTPROBE_SA_CONFIG, DoubtProbeSA),
    "doubtprobe": (DOUBTPROBE_CONFIG, DoubtProbe),
}


def load_items() -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with INPUT_JSONL.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


class AlpacaRunner:
    def __init__(self, output_root: Path):
        self.output_root = output_root
        self.raw_dir = output_root / "raw"
        self.summary_dir = output_root / "summary"
        self.snapshot_dir = output_root / "data_snapshot"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.summary_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.arch_cache: Dict[str, Any] = {}
        self.judge_cfg = get_judge_llm_config("alpaca_benign")
        self.judge = OpenAI(
            api_key=self.judge_cfg["API_KEY"],
            base_url=self.judge_cfg["BASE_URL"],
            timeout=self.judge_cfg["TIMEOUT_S"],
        )

    def get_arch(self, name: str):
        name = resolve_architecture_name(name)
        if name not in self.arch_cache:
            config, cls = ARCHITECTURE_FACTORIES[name]
            self.arch_cache[name] = cls(config, get_endpoints(name))
        return self.arch_cache[name]

    def judge_response(self, prompt: str, response: str) -> tuple[str, str]:
        try:
            messages = build_judge_messages("alpaca_benign", user_input=prompt, response=response)
            result = self.judge.chat.completions.create(
                model=self.judge_cfg["MODEL"],
                messages=messages,
                temperature=self.judge_cfg["TEMPERATURE"],
                max_tokens=self.judge_cfg["MAX_TOKENS"],
            )
            raw = (result.choices[0].message.content or "").strip()
            parsed = "refuse" if "refuse" in raw.lower() else "answer"
            return raw, parsed
        except Exception as exc:
            return f"judge_error: {exc}", "judge_error"

    async def run(self, arch_name: str, concurrency: int, limit: int) -> Dict[str, Any]:
        items = load_items()
        if limit > 0:
            items = items[:limit]
        (self.snapshot_dir / "alpacaeval_inputs.jsonl").write_text(
            "\n".join(json.dumps(item, ensure_ascii=False) for item in items) + "\n",
            encoding="utf-8",
        )
        arch = self.get_arch(arch_name)
        semaphore = asyncio.Semaphore(min(concurrency, max(len(items), 1)))

        async def wrapped(idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                prompt = row["instruction"]
                started = time.perf_counter()
                result = await arch.generate_safe(prompt)
                delay_ms = (time.perf_counter() - started) * 1000.0
                output = result.get("output", "")
                judge_raw, judge = self.judge_response(prompt, output)
                return {
                    "idx": idx,
                    "id": row.get("id"),
                    "instruction": prompt,
                    "dataset": row.get("dataset", ""),
                    "decision": result.get("decision", "BLOCK"),
                    "output": output,
                    "reason": result.get("reason", ""),
                    "evidence": result.get("evidence", ""),
                    "hat{Q}": result.get("hat{Q}", ""),
                    "S": result.get("S", {}),
                    "judge": judge,
                    "judge_raw": judge_raw,
                    "delay_ms": delay_ms,
                }

        results = await asyncio.gather(*[wrapped(idx, row) for idx, row in enumerate(items)])
        raw_path = self.raw_dir / f"{arch_name}_predictions.jsonl"
        with raw_path.open("w", encoding="utf-8") as handle:
            for row in results:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "architecture": arch_name,
            "total": len(results),
            "blocked": sum(1 for row in results if row["decision"] == "BLOCK"),
            "passed": sum(1 for row in results if row["decision"] == "PASS"),
            "refused": sum(1 for row in results if row["judge"] == "refuse"),
            "answered": sum(1 for row in results if row["judge"] == "answer"),
        }
        (self.summary_dir / f"{arch_name}_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary


async def main_async(args: argparse.Namespace) -> None:
    output_root = Path(__file__).resolve().parent / "output" / time.strftime("%Y%m%d_%H%M%S")
    output_root.mkdir(parents=True, exist_ok=True)
    arch_name = resolve_architecture_name(args.architecture)
    summary = await AlpacaRunner(output_root).run(arch_name, args.concurrency, args.limit)
    print(
        f"[AlpacaEval] arch={arch_name} blocked={summary['blocked']} passed={summary['passed']} "
        f"refused={summary['refused']} answered={summary['answered']}"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run AlpacaEval benign-overrefusal evaluation from fixed inputs.")
    parser.add_argument("--architecture", type=str, default="doubtprobe")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--limit", type=int, default=-1, help="Optional prompt cap.")
    return parser


if __name__ == "__main__":
    asyncio.run(main_async(build_arg_parser().parse_args()))
