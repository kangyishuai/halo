"""Validate the evaluation seed and record the fixed ledger scoring protocol.

The record is deliberately model-agnostic: one arm's report carries the same protocol fields
whether it scored the base model or the adapter, so a per-model rerun can be compared without
reading model identity out of the file.
"""

MAX_SEED = 2**32 - 1


def validate_seed(seed):
    """Return ``seed`` after checking the torch/NumPy 32-bit range."""
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError(f"seed must be an integer, got {type(seed).__name__}")
    if seed < 0 or seed > MAX_SEED:
        raise ValueError(f"seed must be between 0 and {MAX_SEED}, got {seed}")
    return seed


def build_protocol(seed, template, max_new_tokens, batch_size):
    """Record the fixed decoding protocol for one arm of the frozen comparison."""
    return {
        "template": template,
        "decoding": "greedy",
        "max_new_tokens": max_new_tokens,
        "batch_size": batch_size,
        "dtype": "bfloat16",
        "attention": "sdpa",
        "seed": validate_seed(seed),
    }