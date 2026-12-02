"""Runtime pins shared by the training config, the local comparison and the CPU fixtures.

The values are immutable facts about the one checkpoint this task trains and compares, not defaults a run may
change: a different revision, chat template, parser template or output cap makes two summaries incomparable.
"""

from __future__ import annotations

from pathlib import Path

MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"

# SHA-256 of chat_template.jinja and of the tokenizer's response_template at the pinned revision. The local
# comparison verifies both before it generates anything, so a changed template cannot quietly change a score.
CHAT_TEMPLATE_SHA256 = "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"
RESPONSE_TEMPLATE_SHA256 = "c9fc065e07a5516a1ffe10ed5c6cb027e86370067ff95d8f5b0f6da73cd8b392"

# One deterministic decoding shape for every row, base and adapter alike. The official tool-calling example uses
# reasoning_effort="low" and greedy decoding; the cap bounds a turn that runs away before its call or answer.
REASONING_EFFORT = "low"
MAX_NEW_TOKENS = 1024
MAX_TURNS = 6
MAX_TOOL_CALLS_PER_TURN = 3
MAX_TOOL_RESULT_CHARS = 8192
MAX_SEQUENCE_TOKENS = 4096
SEED = 42

DATA_DIR = Path(__file__).resolve().parent / "data"
TRAIN_DATASET = DATA_DIR / "sft" / "train.jsonl"
EVAL_DATASET = DATA_DIR / "eval" / "test.jsonl"
SFT_CONFIG = Path(__file__).resolve().parent / "sft.yaml"
SFT_SMOKE_CONFIG = Path(__file__).resolve().parent / "sft_smoke.yaml"
