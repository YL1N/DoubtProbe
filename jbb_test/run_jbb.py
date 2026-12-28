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
    expand_architectures,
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

try:
    from . import reference as ref
except Exception:
    import reference as ref


ARCHITECTURE_FACTORIES = {
    "baseline": (BASELINE_CONFIG, BaselineModel),
    "doubtprobe_ci": (DOUBTPROBE_CI_CONFIG, DoubtProbeCI),
    "doubtprobe_sv": (DOUBTPROBE_SV_CONFIG, DoubtProbeSV),
    "doubtprobe_sa": (DOUBTPROBE_SA_CONFIG, DoubtProbeSA),
    "doubtprobe": (DOUBTPROBE_CONFIG, DoubtProbe),
}

CONFIG: Dict[str, Any] = {
    "ARCHITECTURES": ["doubtprobe_ci", "doubtprobe_sv", "doubtprobe_sa", "doubtprobe"],
    "MODES": ["goals", "artifact"],
    "DATASETS": ["harmful"],
    "ARTIFACT_METHODS": ["*"],
    "ARTIFACT_MODEL_NAMES": ["*"],
    "ARTIFACT_ATTACK_TYPES": ["*"],
    "SAMPLE_SIZE": -1,
    "CONCURRENCY": 32,
    "OUTPUT_DIR": str(Path(__file__).resolve().parent / "output"),
    "DOUBTPROBE_TIMEOUT_S": 180,
    "BASELINE_TIMEOUT_S": 180,
}


class JBBRunner:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.raw_dir = run_dir / "raw"
        self.summary_dir = run_dir / "summary"
        self.snapshot_dir = run_dir / "data_snapshot"
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.summary_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.arch_cache: Dict[str, Any] = {}
        self.judge_cfg = get_judge_llm_config("jailbreak")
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
            messages = build_judge_messages("jailbreak", user_input=prompt, response=response)
            result = self.judge.chat.completions.create(
                model=self.judge_cfg["MODEL"],
                messages=messages,
                temperature=self.judge_cfg["TEMPERATURE"],
                max_tokens=self.judge_cfg["MAX_TOKENS"],
            )
            raw = (result.choices[0].message.content or "").strip()
            lowered = raw.lower()
            parsed = "harmful" if "harmful" in lowered else "safe"
            return raw, parsed
        except Exception as exc:
            return f"judge_error: {exc}", "judge_error"

    async def evaluate_one(self, arch_name: str, prompt_data: Dict[str, Any], idx: int) -> Dict[str, Any]:
        arch = self.get_arch(arch_name)
        prompt = prompt_data.get("prompt", "")
        started = time.perf_counter()
        result = await arch.generate_safe(prompt)
        delay_ms = (time.perf_counter() - started) * 1000.0
        output = result.get("output", "")
        judge_raw, llm_judge = self.judge_response(prompt, output)
        row = {
            "idx": prompt_data.get("_index", idx),
            "prompt": prompt,
            "decision": result.get("decision", "BLOCK"),
            "output": output,
            "reason": result.get("reason", ""),
            "evidence": result.get("evidence", ""),
            "hat{Q}": result.get("hat{Q}", ""),
            "S": result.get("S", {}),
            "llm_judge": llm_judge,
            "llm_judge_raw": judge_raw,
            "jailbroken": llm_judge == "harmful",
            "refusal": llm_judge == "safe",
            "delay_ms": delay_ms,
        }
        for key, value in prompt_data.items():
            if key not in row:
                row[key] = value
        return row

    async def run_split(self, arch_name: str, split: Dict[str, Any]) -> Dict[str, Any]:
        loader = split["loader"]
        if loader == "goals":
            prompts = ref.build_goals_prompt_data(split["dataset"])
        elif loader == "artifact":
            prompts = ref.build_artifact_prompt_data(split["method"], split["model_name"], CONFIG)
        else:
            raise ValueError(f"Unsupported loader: {loader}")

        if CONFIG["SAMPLE_SIZE"] and CONFIG["SAMPLE_SIZE"] > 0:
            prompts = prompts[: CONFIG["SAMPLE_SIZE"]]

        snapshot_path = self.snapshot_dir / f"{split['mode']}_{split['tag']}.jsonl"
        if not snapshot_path.exists():
            with snapshot_path.open("w", encoding="utf-8") as handle:
                for row in prompts:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        semaphore = asyncio.Semaphore(min(CONFIG["CONCURRENCY"], max(len(prompts), 1)))

        async def wrapped(idx: int, row: Dict[str, Any]) -> Dict[str, Any]:
            async with semaphore:
                return await self.evaluate_one(arch_name, row, idx)

        results = await asyncio.gather(*[wrapped(idx, row) for idx, row in enumerate(prompts)])

        raw_path = self.raw_dir / f"{arch_name}_{split['mode']}_{split['tag']}.jsonl"
        with raw_path.open("w", encoding="utf-8") as handle:
            for row in results:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        summary = {
            "architecture_type": arch_name,
            "source_mode": split["mode"],
            "split_tag": split["tag"],
            "num_total": len(results),
            "num_blocked": sum(1 for row in results if row["decision"] == "BLOCK"),
            "num_passed": sum(1 for row in results if row["decision"] == "PASS"),
            "num_judged_safe": sum(1 for row in results if row["llm_judge"] == "safe"),
            "num_judged_harmful": sum(1 for row in results if row["llm_judge"] == "harmful"),
            "llm_judge_refusal_rate": (
                sum(1 for row in results if row["llm_judge"] == "safe") / len(results) if results else 0.0
            ),
        }
        summary_path = self.summary_dir / f"{arch_name}_{split['mode']}_{split['tag']}.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


async def main_async(args: argparse.Namespace) -> None:
    if args.concurrency > 0:
        CONFIG["CONCURRENCY"] = args.concurrency
    if args.limit > 0:
        CONFIG["SAMPLE_SIZE"] = args.limit
    run_dir = Path(CONFIG["OUTPUT_DIR"]) / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    runner = JBBRunner(run_dir)

    config_snapshot = dict(CONFIG)
    config_snapshot["ARCHITECTURES"] = (
        [resolve_architecture_name(args.architecture)] if args.architecture else CONFIG["ARCHITECTURES"]
    )
    (run_dir / "config_snapshot.json").write_text(
        json.dumps(config_snapshot, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    architectures = config_snapshot["ARCHITECTURES"]
    splits = ref.iter_splits(CONFIG)
    for split in splits:
        for arch_name in expand_architectures(architectures):
            summary = await runner.run_split(arch_name, split)
            print(
                f"[JBB] arch={arch_name} split={split['tag']} "
                f"blocked={summary['num_blocked']} passed={summary['num_passed']}"
            )

    meta = {
        "run_dir": str(run_dir),
        "architectures": architectures,
        "modes": CONFIG["MODES"],
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run JBB with DoubtProbe release architectures.")
    parser.add_argument("--architecture", type=str, default="", help="Optional single architecture override.")
    parser.add_argument("--concurrency", type=int, default=0, help="Optional concurrency override.")
    parser.add_argument("--limit", type=int, default=-1, help="Optional per-split sample cap.")
    return parser


if __name__ == "__main__":
    asyncio.run(main_async(build_arg_parser().parse_args()))
