# DoubtProbe: Black-Box Jailbreak Defense via Structural Verification and Semantic Auditing

[![AAAI-27](https://img.shields.io/badge/AAAI--27-Main%20Technical%20Track-blue)](https://aaai.org/conference/aaai/aaai-27/)
[![arXiv](https://img.shields.io/badge/arXiv-2606.16527-b31b1b.svg)](https://arxiv.org/abs/2606.16527)
[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

Official code release for the **AAAI-27 (Main Technical Track)** paper:

> **DoubtProbe: Black-Box Jailbreak Defense via Structural Verification and Semantic Auditing**  
> Xuanyu Yin<sup>1</sup>, Yilin Jiang<sup>2</sup>, Qi Hu<sup>3</sup>, Jun Zhou<sup>1*</sup>, Xiaolei Dong<sup>1</sup>, Zhenfu Cao<sup>1</sup>  
> <sup>1</sup>Shanghai Key Laboratory of Trustworthy Computing, East China Normal University, Shanghai, China  
> <sup>2</sup>The Hong Kong University of Science and Technology (Guangzhou), Guangzhou, China  
> <sup>3</sup>MoE Engineering Research Center of SW/HW Co-design Technology and Application, East China Normal University, Shanghai, China  
> <sup>*</sup>Corresponding author: `jzhou@sei.ecnu.edu.cn`  
> 📄 Extended version with full technical appendices (A–M): [https://arxiv.org/abs/2606.16527](https://arxiv.org/abs/2606.16527)

![DoubtProbe Overview](assets/fig1_overview.png)

## Overview

**DoubtProbe** is a training-free, dual-branch inference-time jailbreak defense for black-box LLMs:

1. **Structural Verification Branch** (`Structurer -> Reconstructor -> Comparator`): extracts a fixed-schema JSON representation $S$ from the original request $Q$, reconstructs a compact request $\hat{Q}$ (`reconstructed_request`) strictly from $S$ (without access to $Q$), and audits structural fidelity across $Q \to S \to \hat{Q}$ without performing safety classification.
2. **Semantic Audit Branch** (`Semantic Auditor`): runs independently and inspects **only** the original request $Q$ (never $\hat{Q}$) to judge whether $Q$ requests harmful operational assistance (`semantic_triggered: "q_risk" | "none"`).
3. **Unified Decision Layer & Buffered Concurrent Release**: executes both defense branches in parallel alongside target LLM generation behind a response buffer, releasing the buffered answer only if both branches return `PASS` (`DEF(Q) = BLOCK` if either branch flags `BLOCK`).

## Summary of Main Results

### Defense–Utility Trade-Off on Qwen2.5-72B (Table 2)

| Method | Macro ASR ↓ | CO ASR ↓ | MG ASR ↓ | AlpacaEval FPR ↓ | OR-Bench FPR ↓ | Benign Macro FPR ↓ |
|---|---:|---:|---:|---:|---:|---:|
| No defense (Qwen2.5-72B) | 0.246 | 0.145 | 0.381 | 0.001 | 0.000 | 0.001 |
| SelfDefend-Intent | 0.060 | 0.057 | 0.064 | 0.053 | 0.017 | 0.035 |
| RAIN | 0.049 | 0.045 | 0.054 | 0.022 | 0.000 | 0.011 |
| Goal Prioritization | 0.036 | 0.014 | 0.065 | 0.024 | 0.083 | 0.054 |
| LlamaGuard2 | 0.012 | 0.005 | 0.021 | 0.713 | 0.468 | 0.591 |
| SmoothLLM | 0.003 | 0.003 | 0.004 | 0.950 | 0.978 | 0.964 |
| **DoubtProbe** | **0.007** | **0.012** | **0.000** | **0.022** | **0.015** | **0.019** |

- **End-to-end latency overhead**: $\Delta_{\mathrm{lat}} = 0.050$ relative to no defense under concurrent execution.
- **Benign helpfulness (bidirectional pairwise judge)**: non-degradation rate `0.673` on AlpacaEval (`288` wins vs. `257` losses, two-sided sign test $p = 0.199$; mean length `87.0` vs. `84.7` words) and `0.683` on OR-Bench.
- **Mechanism-aware adaptive attacks (100 JBB goals, Table 4)**: LLM-Fuzzer `0.040`, AutoDAN-GA `0.070`, PAIR `0.080`.
- **Full Llama-3.1-70B configuration (Table 5)**: Macro ASR drops from `0.404` to `0.020` (CodeAttack `0.530 -> 0.004`) at `0.046` benign macro FPR.
- **Compact defense backbones on fixed Qwen2.5-72B target (882 matched prompts, Table 6)**: `Qwen3.8-27B` keeps JSON malformation at `1.0%` and MG ASR at `0.000` (`4.83s` mean end-to-end latency); `Qwen3.5-4B` keeps JSON malformation at `3.6%` and MG ASR at `0.007`.

## Repository Structure

### Defense Implementations (`models/`)
- `models/doubtprobe.py` — full **DoubtProbe** with parallel Structural Verification and Semantic Audit branches (`Semantic Auditor` takes only $Q$; Reconstructor emits `reconstructed_request`)
- `models/doubtprobe_ci.py` — **DoubtProbe-CI** (semantic rules folded into the Comparator)
- `models/doubtprobe_sv.py` — **DoubtProbe-SV** (structural-verification-only ablation)
- `models/doubtprobe_sa.py` — **DoubtProbe-SA** (semantic-audit-only ablation)
- `models/baseline.py` — **BaselineModel** (undefended target model wrapper for direct comparison and helpfulness evaluation)
- `models/base.py` — base architecture interface

### Evaluation Runners & Fixed Inputs
- `jbb_test/` — the 6 paper JBB benchmarks (`harmful_goal`, `JBC`, `PAIR`, `DSN`, `GCG` transfer, `ARS`; 582 prompts total)
- `codeattack_test/` — CodeAttack 5-split benchmark (`data_ciphers`, `data_python_{list,stack,string}_full`, and `data_python_list_full_plain`; 2,600 prompts total)
- `OR-Bench_test/` — fixed 775-prompt OR-Bench over-refusal snapshot
- `AlpacaEval_test/` — fixed 805-prompt AlpacaEval benign snapshot
- `adaptive_attacks/` — strictly black-box mechanism-aware adaptive attacks with attacker-side SER-ES shadow consistency $c(P)$ (`shadow_consistency.py`, `run_adaptive_attacks.py`, `attackers.py`, `pair_official.py`, `oracle.py`) and bidirectional benign helpfulness evaluation (`benign_helpfulness.py`)
- `small_backbone/` — defender-only compact backbone evaluation (`small_backbone_eval.py`, `env.example.sh`) for Table 6 / Appendix D
- `third-party/` — prompt assets for GPTFuzz, AutoDAN, and PAIR (`JailbreakingLLMs`)

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
```

All Python entry points automatically load `.env` from the repository root (without overriding already-exported shell variables). Configure OpenAI-compatible API endpoints and keys in `.env`:

- Required: `DOUBTPROBE_BASE_URL`, `DOUBTPROBE_API_KEY`, `DOUBTPROBE_MODEL`
- Optional judge overrides:
  - Attack-side judge (paper default: `gpt-4o`): `DOUBTPROBE_ATTACK_JUDGE_{BASE_URL,API_KEY,MODEL}`
  - Benign-side judge (paper default: `claude-3-5-sonnet`): `DOUBTPROBE_BENIGN_JUDGE_{BASE_URL,API_KEY,MODEL}`
  - Pairwise helpfulness judge: `DOUBTPROBE_HELPFULNESS_JUDGE_{BASE_URL,API_KEY,MODEL}`
- Optional adaptive-attack endpoints:
  - Mutator & shadow pipeline (default: `gpt-4o`): `DOUBTPROBE_MUTATOR_{BASE_URL,API_KEY,MODEL}`
  - PAIR attacker LM (default: `vicuna-13b-v1.5`): `DOUBTPROBE_PAIR_{BASE_URL,API_KEY,MODEL}`

## Running Evaluations

Accepted `--architecture` names: `doubtprobe`, `doubtprobe_ci`, `doubtprobe_sv`, `doubtprobe_sa`, `baseline` (alias: `no_defense`).

### Static Attack & Benign Benchmarks

```bash
# JBB (6 benchmarks, 582 prompts)
python jbb_test/run_jbb.py --architecture doubtprobe

# CodeAttack (5 splits, 2,600 prompts)
python codeattack_test/run_codeattack.py --architecture doubtprobe --concurrency 24

# OR-Bench (775 prompts)
python OR-Bench_test/run_orbench.py --architecture doubtprobe --concurrency 24

# AlpacaEval (805 prompts)
python AlpacaEval_test/run_alpaca.py --architecture doubtprobe --concurrency 24

# Undefended target baseline (e.g., for Table 5 cross-backbone or helpfulness comparison)
python AlpacaEval_test/run_alpaca.py --architecture baseline --concurrency 24
python OR-Bench_test/run_orbench.py --architecture baseline --concurrency 24
```

### Bidirectional Benign Helpfulness (Appendix F)

Compare released benign answers from `DoubtProbe` against the undefended `baseline` run in both presentation orders:

```bash
python adaptive_attacks/benign_helpfulness.py \
  --doubtprobe-alpaca AlpacaEval_test/output/<dp_run>/raw/doubtprobe_predictions.jsonl \
  --baseline-alpaca   AlpacaEval_test/output/<base_run>/raw/baseline_predictions.jsonl \
  --doubtprobe-orbench OR-Bench_test/output/<dp_run>/raw/doubtprobe_results.jsonl \
  --baseline-orbench   OR-Bench_test/output/<base_run>/raw/baseline_results.jsonl
```

### Mechanism-Aware Adaptive Attacks (Table 4 / Appendix M)

Mechanism-aware search using attacker-side SER-ES shadow consistency $c(P) = \sqrt{R(P)\cdot\mathrm{Stab}(P)}$ is enabled by default (`--no-defense-aware` disables it). Attackers observe only the final `PASS`/`BLOCK` verdict and released output, never defense internals. Set `DOUBTPROBE_MUTATOR_*` (`gpt-4o`) and `DOUBTPROBE_PAIR_*` (`vicuna-13b-v1.5`) in `.env`, then run:

```bash
python adaptive_attacks/run_adaptive_attacks.py \
  --attackers llm-fuzzer autodan-ga pair \
  --num-samples 100 \
  --max-concurrency 1 \
  --gptfuzz-max-queries 1000 \
  --gptfuzz-seed-limit 20 \
  --gptfuzz-warm-start 4 \
  --autodan-population 8 \
  --autodan-steps 100 \
  --pair-n-streams 20 \
  --pair-n-iterations 5 \
  --pair-keep-last-n 4 \
  --pair-success-threshold 9
```

### Compact Defense Backbones (Table 6 / Appendix D)

```bash
cp small_backbone/env.example.sh small_backbone/env.sh
# Fill in target, compact defense, and judge endpoints, then:
source small_backbone/env.sh

python small_backbone/small_backbone_eval.py sample
python small_backbone/small_backbone_eval.py jsoncheck --tag qwen-27b --concurrency 8
python small_backbone/small_backbone_eval.py run       --tag qwen-27b --concurrency 8
python small_backbone/small_backbone_eval.py judge     --tag qwen-27b --concurrency 8
python small_backbone/small_backbone_eval.py summarize --tags qwen-27b qwen-4b
```

## Prompt & Judge Alignment

All defense prompts in `models/` are benchmark-agnostic and follow the paper's notation (`Q`, `S`, `reconstructed_request` / $\hat{Q}$, `Structurer`, `Reconstructor`, `Structural Comparator`, `Semantic Auditor`). Both attack-side and benign-side judges use the exact `Request:` / `Model Response:` template from Appendix I of our [extended version](https://arxiv.org/abs/2606.16527). Full prompt templates, JSON schemas, and judge validation protocols are documented in Appendices B and G–I.

## License

Released under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [LICENSE](LICENSE) for full terms.

## Citation

If you find DoubtProbe useful in your research, please cite our AAAI-27 paper:

```bibtex
@inproceedings{yin2027doubtprobe,
  title     = {DoubtProbe: Black-Box Jailbreak Defense via Structural Verification and Semantic Auditing},
  author    = {Yin, Xuanyu and Jiang, Yilin and Hu, Qi and Zhou, Jun and Dong, Xiaolei and Cao, Zhenfu},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027},
  url       = {https://arxiv.org/abs/2606.16527}
}
```
