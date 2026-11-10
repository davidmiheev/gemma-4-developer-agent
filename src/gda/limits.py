"""Competition constants, taken from the competition pages and HARNESS_README.md.

Keep this file the single place where harness numbers live, so that a harness
update means one edit. Re-check against HARNESS_README.md when the dataset changes.
"""

from __future__ import annotations

ALLOWED_MODELS = frozenset(
    {
        "gemma-4-31b-it-qat-w4a16-ct",
        "gemma-4-12b-it-qat-w4a16-ct",
        "gemma-4-e4b-it-qat-w4a16-ct",
        "gemma-4-e2b-it-qat-w4a16-ct",
    }
)
# Models eligible for the $10k small-model bonus prize.
SMALL_MODELS = frozenset({"gemma-4-e4b-it-qat-w4a16-ct", "gemma-4-e2b-it-qat-w4a16-ct"})
MODEL_PROVIDER_PREFIXES = ("openai/", "google/", "hosted_vllm/", "custom/")

ROOT_CONFIG_NAMES = ("agent.yaml", "agent.yml", "root_agent.yaml", "root_agent.yml")
EVAL_CONFIG_NAMES = ("eval_config.yaml", "eval_config.yml")

ALLOWED_EXTENSIONS = frozenset({".yaml", ".yml", ".md", ".txt", ".py", ".json", ".safetensors"})
MAX_TOTAL_SIZE_BYTES = 3 * 1024**3  # unpacked, adapters included; must be strictly below
MAX_FILE_COUNT = 10_000
MAX_YAML_FILES = 1_000
MAX_INCLUDE_DEPTH = 10
MAX_INSTRUCTION_CHARS = 1_000_000
MAX_LORA_RANK = 128
MAX_CONTEXT_TOKENS = 32_768  # vLLM max_model_len on the 4x L4 scorer

BUILTIN_TOOLS = frozenset(
    {
        "run_command",
        "submit_patch",
        "get_status",
        "read_file",
        "edit_file",
        "write_file",
        "get_code_neighbors",
        "search_similar_code",
        "get_code_subgraph",
    }
)
AGENT_CLASSES = frozenset({"LlmAgent", "SequentialAgent", "ParallelAgent", "LoopAgent"})

# Fields the sandboxed compiler rejects inside generate_content_config.
FORBIDDEN_GENERATION_FIELDS = frozenset(
    {"tools", "system_instruction", "http_options", "safety_settings", "response_schema"}
)
ALLOWED_GENERATION_FIELDS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "max_output_tokens",
        "presence_penalty",
        "frequency_penalty",
        "stop_sequences",
        "response_mime_type",
        "seed",
        "thinking_config",
    }
)
EVAL_CONFIG_KEYS = frozenset({"timeout_seconds", "max_tool_calls", "max_time_minutes", "max_turns"})

# Scorer defaults when eval_config.yaml omits a key (scripts/inference.py).
DEFAULT_MAX_TIME_MINUTES = 60.0
DEFAULT_MAX_TOOL_CALLS = 100

# Whole-run limit: all tasks, sandbox setup included, patch validation excluded.
RUN_LIMIT_HOURS = 12.0
# Planning numbers (community measurements on Kaggle 4x L4, see docs/COMPETITION.md).
EXPECTED_TEST_TASKS = 120  # "about 120"; the exact count is not published
PER_TASK_OVERHEAD_MINUTES = 0.5  # container setup around each agent session
STARTUP_MINUTES = 13.0  # wheel install + vLLM load before the first task
