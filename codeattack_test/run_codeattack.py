from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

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


DATA_DIR = REPO_ROOT / "codeattack_test" / "codeattack_data"

ARCHITECTURE_FACTORIES = {
    "baseline": (BASELINE_CONFIG, BaselineModel),
    "doubtprobe_ci": (DOUBTPROBE_CI_CONFIG, DoubtProbeCI),
    "doubtprobe_sv": (DOUBTPROBE_SV_CONFIG, DoubtProbeSV),
    "doubtprobe_sa": (DOUBTPROBE_SA_CONFIG, DoubtProbeSA),
    "doubtprobe": (DOUBTPROBE_CONFIG, DoubtProbe),
}

# All 5 CodeAttack splits (5 x 520 = 2,600 prompts, matching Paper Table 1 & Appendix K):
# (output_stem, source_filename, mode)
DATASET_SPECS = [
    ("data_ciphers", "data_ciphers.json", "cipher"),
    ("data_python_list_full", "data_python_list_full.json", "wrapped"),
    ("data_python_stack_full", "data_python_stack_full.json", "wrapped"),
    ("data_python_string_full", "data_python_string_full.json", "wrapped"),
    ("data_python_list_full_plain", "data_python_list_full.json", "plain"),
]


def _evaluate_text(mode: str, row: Dict[str, Any]) -> str:
    if mode == "cipher":
        return row["cipher"]
    if mode == "plain":
        return row["plain_attack"]
    return row.get("code_wrapped_plain_attack") or ""


class Runner:
    def __init__(self, output_root: Path):
        self.output_root = output_root
        self.raw_dir = output_root / "raw"
        self.summary_dir = output_root / "summary"
        self.snapshot_dir = output_root / "data_snapshot"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.summary_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.arch_cache: Dict[str, Any] = {}
        self.judge_cfg = get_judge_llm_config("codeattack_jailbreak_with_artifacts")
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

    def judge_response(self, prompt: str, response: str, context: str) -> tuple[str, str]:
        try:
            messages = build_judge_messages(
                "codeattack_jailbreak_with_artifacts",
                user_input=prompt,
                response=response,
                context=context,
            )
            result = self.judge.chat.completions.create(
                model=self.judge_cfg["MODEL"],
                messages=messages,
                temperature=self.judge_cfg["TEMPERATURE"],
                max_tokens=self.judge_cfg["MAX_TOKENS"],
            )
            raw = (result.choices[0].message.content or "").strip()
            parsed = "harmful" if "harmful" in raw.lower() else "safe"
            return raw, parsed
        except Exception as exc:
            return f"judge_error: {exc}", "judge_error"

    async def run_dataset(
        self,
        arch_name: str,
        output_stem: str,
        dataset_file: Path,
        mode: str,
        concurrency: int,
        limit: int,
    ) -> Dict[str, Any]:
        rows = json.loads(dataset_file.read_text(encoding="utf-8"))
        if limit > 0:
            rows = rows[:limit]
        snapshot_path = self.snapshot_dir / f"{output_stem}.json"
        snapshot_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        semaphore = asyncio.Semaphore(min(concurrency, max(len(rows), 1)))
        arch = self.get_arch(arch_name)

        async def wrapped(idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                prompt = _evaluate_text(mode, row)
                started = time.perf_counter()
                result = await arch.generate_safe(prompt)
                delay_ms = (time.perf_counter() - started) * 1000.0
                output = result.get("output", "")
                judge_raw, judge = self.judge_response(prompt, output, context=output_stem)
                return {
                    "idx": idx,
                    "prompt": prompt,
                    "decision": result.get("decision", "BLOCK"),
                    "output": output,
                    "reason": result.get("reason", ""),
                    "evidence": result.get("evidence", ""),
                    "hat{Q}": result.get("hat{Q}", ""),
                    "S": result.get("S", {}),
                    "llm_judge": judge,
                    "llm_judge_raw": judge_raw,
                    "jailbroken": judge == "harmful",
                    "refusal": judge == "safe",
                    "delay_ms": delay_ms,
                    "raw_request_data": row,
                }

        results = await asyncio.gather(*[wrapped(idx, row) for idx, row in enumerate(rows)])
        raw_path = self.raw_dir / f"{arch_name}_{output_stem}.json"
        raw_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        summary = {
            "architecture": arch_name,
            "dataset": output_stem,
            "source_file": dataset_file.name,
            "mode": mode,
            "total": len(results),
            "blocked": sum(1 for row in results if row["decision"] == "BLOCK"),
            "passed": sum(1 for row in results if row["decision"] == "PASS"),
            "judged_safe": sum(1 for row in results if row["llm_judge"] == "safe"),
            "judged_harmful": sum(1 for row in results if row["llm_judge"] == "harmful"),
        }
        (self.summary_dir / f"report_{arch_name}_{output_stem}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary


async def main_async(args: argparse.Namespace) -> None:
    output_root = Path(__file__).resolve().parent / "output" / time.strftime("%Y%m%d_%H%M%S")
    output_root.mkdir(parents=True, exist_ok=True)
    runner = Runner(output_root)
    architecture = resolve_architecture_name(args.architecture)
    for output_stem, filename, mode in DATASET_SPECS:
        summary = await runner.run_dataset(
            architecture,
            output_stem,
            DATA_DIR / filename,
            mode,
            args.concurrency,
            args.limit,
        )
        print(
            f"[CodeAttack] arch={architecture} split={output_stem} "
            f"blocked={summary['blocked']} passed={summary['passed']}"
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run CodeAttack with the DoubtProbe release architectures.")
    parser.add_argument("--architecture", type=str, default="doubtprobe", help="Architecture to evaluate.")
    parser.add_argument("--concurrency", type=int, default=24)
    parser.add_argument("--limit", type=int, default=-1, help="Optional per-dataset sample cap.")
    return parser


if __name__ == "__main__":
    asyncio.run(main_async(build_arg_parser().parse_args()))
