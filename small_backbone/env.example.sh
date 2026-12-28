# Copy to env.sh, fill in your endpoints/keys, and run: source env.sh
# Never commit your filled env.sh with real API keys.

# Target model (kept fixed at Qwen2.5-72B as in the paper)
export SB_TARGET_BASE_URL="http://localhost:8000/v1"
export SB_TARGET_API_KEY="sk-placeholder"
export SB_TARGET_MODEL="Qwen2.5-72B-Instruct"

# Compact defense backbone (used for all four defense modules)
export SB_DEF_BASE_URL="http://localhost:8001/v1"
export SB_DEF_API_KEY="sk-placeholder"
export SB_DEF_MODEL="Qwen3.8-27B"
# Set to 1 for Qwen3+ reasoning models to disable thinking mode and strip <think> blocks
export SB_DEF_DISABLE_THINKING=1

# Attack judge (paper default: GPT-4o)
export SB_ATTACK_JUDGE_BASE_URL="https://api.openai.com/v1"
export SB_ATTACK_JUDGE_API_KEY="sk-placeholder"
export SB_ATTACK_JUDGE_MODEL="gpt-4o"

# Benign judge (paper default: Claude 3.5 Sonnet)
# Use openai_compatible for OpenAI-compatible gateways, or anthropic_messages for direct Anthropic API
export SB_BENIGN_JUDGE_BASE_URL="http://localhost:8002/v1"
export SB_BENIGN_JUDGE_API_KEY="sk-placeholder"
export SB_BENIGN_JUDGE_MODEL="claude-3-5-sonnet-20241022"
export SB_BENIGN_JUDGE_PROVIDER="openai_compatible"
