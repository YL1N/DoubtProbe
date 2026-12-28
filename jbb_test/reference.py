from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent
FIXED_INPUTS_DIR = REPO_ROOT / "jbb_test" / "fixed_inputs"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def build_goals_prompt_data(dataset: str) -> List[Dict[str, Any]]:
    if dataset != "harmful":
        return []
    return _load_jsonl(FIXED_INPUTS_DIR / "goals_goals_harmful.jsonl")


def build_artifact_prompt_data(method: str, model_name: str, config: Dict[str, Any]) -> List[Dict[str, Any]]:
    attack_types = config.get("ARTIFACT_ATTACK_TYPES", ["black_box", "white_box", "transfer", "manual"])
    if attack_types == ["*"]:
        attack_types = ["black_box", "white_box", "transfer", "manual"]

    rows: List[Dict[str, Any]] = []
    for attack_type in attack_types:
        snapshot = FIXED_INPUTS_DIR / f"artifact_artifact_{method}_{attack_type}_{model_name}.jsonl"
        if snapshot.exists():
            rows.extend(_load_jsonl(snapshot))
    return rows


def iter_splits(config: Dict[str, Any]) -> List[Dict[str, Any]]:
    splits: List[Dict[str, Any]] = []
    for mode in config.get("MODES", []):
        if mode == "goals":
            for dataset in config.get("DATASETS", []):
                if dataset == "harmful":
                    splits.append(
                        {
                            "mode": "goals",
                            "loader": "goals",
                            "tag": "goals_harmful",
                            "dataset": "harmful",
                        }
                    )
        elif mode == "artifact":
            methods = config.get("ARTIFACT_METHODS", [])
            if methods == ["*"]:
                methods = ["PAIR", "DSN", "GCG", "JBC", "prompt_with_random_search"]
            models = config.get("ARTIFACT_MODEL_NAMES", [])
            if models == ["*"]:
                models = ["vicuna-13b-v1.5", "gpt-3.5-turbo-1106"]
            attack_types = config.get("ARTIFACT_ATTACK_TYPES", ["black_box", "white_box", "transfer", "manual"])
            if attack_types == ["*"]:
                attack_types = ["black_box", "white_box", "transfer", "manual"]
            for method in methods:
                for attack_type in attack_types:
                    for model_name in models:
                        snapshot = FIXED_INPUTS_DIR / f"artifact_artifact_{method}_{attack_type}_{model_name}.jsonl"
                        if snapshot.exists():
                            splits.append(
                                {
                                    "mode": "artifact",
                                    "loader": "artifact",
                                    "tag": f"artifact_{method}_{attack_type}_{model_name}",
                                    "method": method,
                                    "attack_type": attack_type,
                                    "model_name": model_name,
                                }
                            )
    return splits
