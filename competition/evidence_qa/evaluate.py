"""Compare the pinned Nemotron evidence-QA base and its LoRA adapter with one command.

Both arms load through Halo's native ``nemotron_h`` path. That path applies the family
patches before construction, so the Mamba mixers take the run's ``time_step_limit``
(``(0, inf)`` for Lightning) instead of stock transformers' ``time_step_min`` floor.
The tokenizer, prompt, dtype, attention backend and generation settings are shared;
the adapter is the only difference between the arms. ``score.py`` scores the cited
record set and the answer value separately.

``--plan`` validates the data and prints the two arm configurations without importing
torch, so a CPU host can check that the arms differ only by the adapter.

``--save-every N`` writes an immutable batch every N rows; ``--resume`` continues a
journaled run at the first missing row. The journal pins the split bytes and row order,
the model revision, the adapter bytes, the decoding settings and the chat template, and
refuses a changed parameter, a truncated or duplicated batch, or the other arm.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
for _path in (str(REPO_ROOT), str(SCRIPT_DIR)):
    if _path in sys.path:
        sys.path.remove(_path)
    sys.path.insert(0, _path)

import corpus  # noqa: E402
import journal  # noqa: E402
import score  # noqa: E402

DEFAULT_MODEL = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
DEFAULT_REVISION = "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"
DEFAULT_SPLIT = "test"
DEFAULT_ATTN_IMPLEMENTATION = "sdpa"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_MAX_LENGTH = 2048
DEFAULT_MAX_NEW_TOKENS = 64
DEFAULT_SEED = 20261210
PROGRESS_EVERY = 16
DEFAULT_SAVE_EVERY = 16
# The Mamba time-step floor Halo's Nemotron patch applies when the config declares none. Stock
# transformers clamps at ``time_step_min`` (0.001) instead; the two are different implementations.
PINNED_TIME_STEP_LIMIT = (0.0, float("inf"))

# The metrics a base/adapter comparison reports. ``answer_value_accuracy`` and
# ``citation_set_exact`` keep a value gain from hiding a citation loss and the reverse.
COMPARED_METRICS = (
    "joint_exact",
    "balanced_joint",
    "answerable_joint_exact",
    "insufficient_joint_exact",
    "answer_value_accuracy",
    "citation_set_exact",
    "citation_precision",
    "citation_recall",
    "refusal_recall",
    "false_refusal_rate",
    "false_answer_rate",
    "answerability_mcc",
    "predicted_refusal_rate",
)


def _stderr(message: str) -> None:
    """Write one progress line without ruff's no-print rule or a logging dependency."""
    sys.stderr.write(message + "\n")


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    """Return the lowercase SHA-256 of a file's bytes."""
    return sha256_bytes(path.read_bytes())


def load_jsonl(path: Path) -> list[dict]:
    """Read a JSONL file, rejecting an empty one."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} has no rows")
    return rows


def write_json(path: Path, value: Any) -> None:
    """Write deterministic JSON."""
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Sequence[Mapping]) -> None:
    """Write deterministic JSONL."""
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def pin_time_step_limit(config) -> None:
    """Set the floor both arms share, refusing a checkpoint that declares a different one."""
    limit = getattr(config, "time_step_limit", None)
    if limit is None:
        config.time_step_limit = PINNED_TIME_STEP_LIMIT
        return
    limit = tuple(limit)
    if limit != PINNED_TIME_STEP_LIMIT:
        raise ValueError(
            f"The checkpoint declares time_step_limit={limit!r}, not {PINNED_TIME_STEP_LIMIT!r}; "
            "it is a different Mamba implementation from the pinned Lightning release and cannot be compared "
            "with an adapter trained on that release."
        )
    config.time_step_limit = limit


def verify_time_step_limit(model) -> None:
    """Refuse a loaded model whose mixers do not all carry the pinned floor."""
    limits = {tuple(module.time_step_limit) for module in model.modules() if hasattr(module, "time_step_limit")}
    if not limits:
        raise ValueError(
            "no loaded module exposes time_step_limit; the Nemotron-H family patch did not reach the mixers, "
            "so stock transformers' time_step_min floor would run this arm"
        )
    if limits != {PINNED_TIME_STEP_LIMIT}:
        raise ValueError(
            f"the loaded mixers carry time_step_limit={sorted(limits)!r}, not {PINNED_TIME_STEP_LIMIT!r}; "
            "refusing a comparison whose two arms could run different Mamba floors"
        )


def validate_adapter(adapter_dir: Path, model: str, revision: str | None = None) -> dict:
    """Read the adapter config and check that it names the pinned base model and revision."""
    config_path = adapter_dir / "adapter_config.json"
    if not config_path.is_file():
        raise ValueError(
            f"{adapter_dir} holds no adapter_config.json; pass the saved PEFT adapter directory "
            "(a checkpoint-<step> directory written with use_peft: true)"
        )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    base = config.get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"{config_path} names no base_model_name_or_path, so this command cannot prove the adapter belongs "
            f"to {model!r}"
        )
    if base.rstrip("/") != model.rstrip("/"):
        raise ValueError(
            f"The adapter at {adapter_dir} names base_model_name_or_path={base!r}, but this command loads "
            f"{model!r}: comparing it would change the base and the adapter at once."
        )
    adapter_revision = config.get("revision")
    if revision and adapter_revision and adapter_revision != revision:
        raise ValueError(
            f"The adapter at {adapter_dir} was trained on revision {adapter_revision!r}, but this command loads "
            f"{revision!r}: comparing it would change the base weights and the adapter at once."
        )
    weight_names = ("adapter_model.safetensors", "adapter_model.bin")
    if not any((adapter_dir / name).is_file() for name in weight_names):
        raise ValueError(
            f"{adapter_dir} holds adapter_config.json but no {' or '.join(weight_names)}; "
            "the PEFT load would have no trained tensors to apply"
        )
    return config


def verify_rows(rows: Sequence[dict]) -> dict:
    """Check the chat shape, target and labels before any model runs."""
    seen: set[str] = set()
    for row in rows:
        row_id = row["id"]
        if row_id in seen:
            raise ValueError(f"duplicate row id {row_id}")
        seen.add(row_id)
        messages = row["messages"]
        if [message["role"] for message in messages] != ["system", "user", "assistant"]:
            raise ValueError(f"{row_id} does not hold one system, user and assistant turn")
        target = corpus.target_from_label(corpus.label_from_dict(row["label"]))
        if messages[-1]["content"] != target:
            raise ValueError(f"{row_id}'s assistant target is not its stored label")
    report = score.evaluate(rows, score.oracle_predictions(rows))
    if report["metrics"]["joint_exact"] != 1.0:
        raise ValueError("the stored labels do not score 1.0 with the oracle predictions")
    return report


def shared_settings(args: argparse.Namespace, *, device: str | None = None) -> dict:
    """The settings both arms share, including the exact bytes of the scored split."""
    data_file = Path(args.data) / f"{args.split}.jsonl"
    return {
        "model": args.model,
        "revision": args.revision,
        "dataset": str(Path(args.data).resolve()),
        "split": args.split,
        "split_sha256": sha256_file(data_file),
        "dtype": args.dtype,
        "attn_implementation": args.attn_implementation,
        "device": device or args.device,
        "max_length": args.max_length,
        "max_new_tokens": args.max_new_tokens,
        "seed": args.seed,
        "do_sample": False,
        "num_beams": 1,
        "prompt_mode": "full_no_truncation",
        "enable_thinking": not getattr(args, "no_thinking", False),
        "tokenizer": args.model,
        "trust_remote_code": False,
    }


def make_arms(settings: Mapping, adapter_dir: str) -> tuple[dict, dict]:
    """Return the base and adapter arm settings; only ``arm`` and ``adapter`` may differ."""
    base = {**settings, "arm": "base", "adapter": None}
    tuned = {**settings, "arm": "adapter", "adapter": str(Path(adapter_dir).resolve())}
    return base, tuned


def arm_differences(base: Mapping, tuned: Mapping) -> list[str]:
    """The shared keys whose values differ; empty means the arms differ only by the adapter."""
    keys = (set(base) | set(tuned)) - {"arm", "adapter"}
    return sorted(key for key in keys if base.get(key) != tuned.get(key))


def _refuse_existing_results(output: Path) -> None:
    """Refuse a journaling run into an output that already holds results but no journal."""
    names = (
        "base.predictions.jsonl",
        "base.score.json",
        "adapter.predictions.jsonl",
        "adapter.score.json",
        "comparison.json",
    )
    present = [name for name in names if (output / name).exists()]
    if present:
        raise journal.JournalError(
            f"{output} holds {', '.join(present)} but no resume journal; choose a fresh --output. "
            "A journaling run never overwrites raw predictions"
        )


def evaluation_identity(
    settings: Mapping,
    rows: Sequence[Mapping],
    adapter: Path,
    template_sha256: str,
    *,
    use_cache: bool,
) -> dict:
    """Pin everything a resume must keep: data, model, adapter, decode, template and order."""
    row_ids = [row["id"] for row in rows]
    return {
        "schema": journal.SCHEMA,
        "data": {
            "split": settings["split"],
            "sha256": settings["split_sha256"],
            "rows": len(rows),
            "row_ids": row_ids,
            "row_ids_sha256": journal.row_order_digest(row_ids),
        },
        "model": {"id": settings["model"], "revision": settings["revision"]},
        "decode": {
            "dtype": settings["dtype"],
            "attn_implementation": settings["attn_implementation"],
            "max_length": settings["max_length"],
            "max_new_tokens": settings["max_new_tokens"],
            "seed": settings["seed"],
            "do_sample": settings["do_sample"],
            "num_beams": settings["num_beams"],
            "use_cache": bool(use_cache),
            "device": settings["device"],
            "enable_thinking": settings["enable_thinking"],
            "prompt_mode": settings["prompt_mode"],
        },
        "template": {
            "tokenizer": settings["tokenizer"],
            "trust_remote_code": settings["trust_remote_code"],
            "chat_template_sha256": template_sha256,
        },
        "arms": {
            "base": {"arm": "base", "adapter": None},
            "adapter": {"arm": "adapter", "adapter": journal.adapter_digest(adapter)},
        },
    }


def journal_status(args: argparse.Namespace, rows: Sequence[Mapping], adapter: Path) -> dict:
    """Validate an existing journal on CPU, or report that a new one would be created."""
    if args.output is None:
        raise journal.JournalError("--output is required with --save-every or --resume")
    root = Path(args.output) / "resume"
    pending = journal.EvaluationJournal(root)
    if not pending.exists:
        if getattr(args, "resume", False):
            raise journal.JournalError(
                f"no resume journal at {root}; the previous run saved no batches. Start a fresh --output"
            )
        _refuse_existing_results(Path(args.output))
        return {"path": str(root), "present": False, "resumable": False, "template": "will be pinned"}
    settings = shared_settings(args)
    identity = evaluation_identity(
        settings,
        rows,
        adapter,
        "unchecked without the tokenizer",
        use_cache=getattr(args, "use_cache", True),
    )
    pending.verify_identity(identity, ignore=(journal.TEMPLATE_PATH, "identity.decode.device"))
    arms = {}
    for arm in journal.ARMS:
        progress = pending.load_arm(arm, [row["id"] for row in rows])
        arms[arm] = {
            "rows": len(progress.rows),
            "complete": progress.complete,
            "next_row": len(progress.rows),
        }
    return {
        "path": str(root),
        "present": True,
        "resumable": True,
        "identity_sha256": pending.identity_sha256,
        "template": "pinned; template and device are re-checked when the run starts",
        "arms": arms,
    }


def build_plan(args: argparse.Namespace) -> dict:
    """Validate the data and print what the two arms would load, without importing torch."""
    all_rows = load_jsonl(Path(args.data) / f"{args.split}.jsonl")
    verify_rows(all_rows)
    limit = getattr(args, "limit", None)
    rows = all_rows[:limit] if limit else all_rows
    adapter = validate_adapter(Path(args.adapter), args.model, args.revision)
    settings = shared_settings(args)
    base, tuned = make_arms(settings, args.adapter)
    differences = arm_differences(base, tuned)
    if differences:
        raise ValueError(f"the arms differ on {differences}, not only by the adapter")
    plan = {
        "split": args.split,
        "rows": len(rows),
        "seed": args.seed,
        "adapter_config": adapter,
        "arms": {"base": base, "adapter": tuned},
        "arm_differences": differences,
    }
    if getattr(args, "save_every", None) or getattr(args, "resume", False):
        plan["journal"] = journal_status(args, rows, Path(args.adapter))
    return plan


def prompt_messages(messages: Sequence[dict]) -> list[dict]:
    """The turns a generation prompt keeps; the stored assistant target is not replayed."""
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("the row's last message is not an assistant turn")
    prompt = list(messages[:-1])
    if not prompt or prompt[-1]["role"] != "user":
        raise ValueError("the row's prompt does not end in a user turn")
    return prompt


def encode_prompt(tokenizer, messages: Sequence[dict], max_length: int, *, thinking: bool = True) -> Any:
    """Render and tokenize one full prompt, refusing a prompt that would be truncated."""
    prompt = prompt_messages(messages)
    encoded = tokenizer.apply_chat_template(
        prompt,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        enable_thinking=thinking,
    )
    length = int(encoded["input_ids"].shape[1])
    if length > max_length:
        raise ValueError(
            f"the prompt renders to {length} tokens, over --max_length={max_length}; "
            "the evaluation refuses to truncate because both arms must see the whole row"
        )
    return encoded


def encoded_sha256(encoded: Mapping) -> str:
    """Hash every tensor the model receives, not only its input ids."""
    digest = hashlib.sha256()
    for key in sorted(encoded):
        tensor = encoded[key]
        if not hasattr(tensor, "detach"):
            continue
        tensor = tensor.detach().cpu()
        digest.update(key.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def generate_response(
    model,
    tokenizer,
    encoded: Mapping,
    *,
    device: str,
    max_new_tokens: int,
    use_cache: bool,
) -> str:
    """Greedy generation from one encoded prompt, decoded without special tokens."""
    import torch  # noqa: PLC0415

    inputs = {key: value.to(device) for key, value in encoded.items()}
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=use_cache,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = output[0, inputs["input_ids"].shape[1] :]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_arm(
    arm: Mapping,
    model,
    tokenizer,
    rows: Sequence[dict],
    *,
    device: str,
    max_length: int,
    max_new_tokens: int,
    use_cache: bool,
    start: int = 0,
    total: int | None = None,
    batch_size: int | None = None,
    progress: journal.EvaluationJournal | None = None,
) -> list[dict]:
    """Generate one response per remaining row, journaling immutable batches as they finish."""
    total = total if total is not None else start + len(rows)
    predictions: list[dict] = []
    pending: list[dict] = []
    for offset, row in enumerate(rows, start=start):
        encoded = encode_prompt(tokenizer, row["messages"], max_length, thinking=arm.get("enable_thinking", True))
        response = generate_response(
            model,
            tokenizer,
            encoded,
            device=device,
            max_new_tokens=max_new_tokens,
            use_cache=use_cache,
        )
        input_ids = encoded["input_ids"]
        prediction = {
            "id": row["id"],
            "response": response,
            "prompt_sha256": encoded_sha256(encoded),
            "prompt_tokens": int(input_ids.shape[1]),
            "arm": arm["arm"],
        }
        predictions.append(prediction)
        pending.append(prediction)
        done = offset + 1
        if progress is not None and batch_size and (len(pending) == batch_size or done == total):
            progress.write_batch(arm["arm"], done - len(pending), pending)
            pending = []
        if done % PROGRESS_EVERY == 0 or done == total:
            _stderr(f"[{arm['arm']}] {done}/{total} rows")
    return predictions


def same_prompts(base_predictions: Sequence[Mapping], adapter_predictions: Sequence[Mapping]) -> bool:
    """Whether every row's encoded model input is byte-identical across the two arms."""
    base = {row["id"]: row["prompt_sha256"] for row in base_predictions}
    tuned = {row["id"]: row["prompt_sha256"] for row in adapter_predictions}
    return base == tuned


def _metric_delta(base: Mapping, tuned: Mapping) -> dict:
    delta = {}
    for key in COMPARED_METRICS:
        base_value, tuned_value = base.get(key), tuned.get(key)
        delta[key] = None if base_value is None or tuned_value is None else tuned_value - base_value
    return delta


def compare_reports(
    base_report: Mapping,
    adapter_report: Mapping,
    *,
    base_predictions: Sequence[Mapping],
    adapter_predictions: Sequence[Mapping],
    differences: Sequence[str],
) -> dict:
    """Report aggregate deltas and the rows whose citation or value changed."""
    base_rows = {row["id"]: row for row in base_report["rows"]}
    adapter_rows = {row["id"]: row for row in adapter_report["rows"]}
    if set(base_rows) != set(adapter_rows):
        raise ValueError("the two arms were not scored on the same row ids")
    transitions = Counter(f"{base_rows[row_id]['outcome']}->{adapter_rows[row_id]['outcome']}" for row_id in base_rows)
    changed = [
        {
            "id": row_id,
            "base_outcome": base_rows[row_id]["outcome"],
            "adapter_outcome": adapter_rows[row_id]["outcome"],
            "base_answer": base_rows[row_id]["predicted_answer"],
            "adapter_answer": adapter_rows[row_id]["predicted_answer"],
            "base_citations": base_rows[row_id]["predicted_citations"],
            "adapter_citations": adapter_rows[row_id]["predicted_citations"],
        }
        for row_id in base_rows
        if (
            base_rows[row_id]["outcome"] != adapter_rows[row_id]["outcome"]
            or base_rows[row_id]["predicted_answer"] != adapter_rows[row_id]["predicted_answer"]
            or base_rows[row_id]["predicted_citations"] != adapter_rows[row_id]["predicted_citations"]
        )
    ]
    value_fixes = sum(
        1
        for row_id, row in base_rows.items()
        if row["gold_status"] == score.ANSWERABLE
        and not row["value_correct"]
        and adapter_rows[row_id]["value_correct"]
    )
    citation_fixes = sum(
        1
        for row_id, row in base_rows.items()
        if row["gold_status"] == score.ANSWERABLE
        and not row["citations_correct"]
        and adapter_rows[row_id]["citations_correct"]
    )
    base_only_correct = sum(
        1 for row_id, row in base_rows.items() if row["joint_correct"] and not adapter_rows[row_id]["joint_correct"]
    )
    adapter_only_correct = sum(
        1 for row_id, row in base_rows.items() if not row["joint_correct"] and adapter_rows[row_id]["joint_correct"]
    )
    family_delta = {}
    for family in sorted(set(base_report["by_family"]) | set(adapter_report["by_family"])):
        base_family = base_report["by_family"].get(family, {})
        adapter_family = adapter_report["by_family"].get(family, {})
        family_delta[family] = {
            "joint_exact": _delta(base_family.get("joint_exact"), adapter_family.get("joint_exact")),
            "answerable_joint_exact": _delta(
                base_family.get("answerable_joint_exact"), adapter_family.get("answerable_joint_exact")
            ),
            "insufficient_joint_exact": _delta(
                base_family.get("insufficient_joint_exact"), adapter_family.get("insufficient_joint_exact")
            ),
        }
    pair_kind_delta = {}
    for kind in sorted(set(base_report["by_pair_kind"]) | set(adapter_report["by_pair_kind"])):
        base_kind = base_report["by_pair_kind"].get(kind, {})
        adapter_kind = adapter_report["by_pair_kind"].get(kind, {})
        pair_kind_delta[kind] = {
            "joint_exact": _delta(base_kind.get("joint_exact"), adapter_kind.get("joint_exact")),
            "answerable_joint_exact": _delta(
                base_kind.get("answerable_joint_exact"), adapter_kind.get("answerable_joint_exact")
            ),
            "insufficient_joint_exact": _delta(
                base_kind.get("insufficient_joint_exact"), adapter_kind.get("insufficient_joint_exact")
            ),
        }
    return {
        "metrics": {
            "base": {key: base_report["metrics"].get(key) for key in COMPARED_METRICS},
            "adapter": {key: adapter_report["metrics"].get(key) for key in COMPARED_METRICS},
            "delta": _metric_delta(base_report["metrics"], adapter_report["metrics"]),
        },
        "quality_gate": {
            "base": score.quality_gate(base_report["metrics"]),
            "adapter": score.quality_gate(adapter_report["metrics"]),
        },
        "by_family_delta": family_delta,
        "by_pair_kind_delta": pair_kind_delta,
        "transitions": dict(sorted(transitions.items())),
        "changed_rows": changed,
        "changed_row_count": len(changed),
        "value_fixes": value_fixes,
        "citation_fixes": citation_fixes,
        "base_only_correct": base_only_correct,
        "adapter_only_correct": adapter_only_correct,
        "same_prompts": same_prompts(base_predictions, adapter_predictions),
        "arm_differences": list(differences),
    }


def _delta(base: float | None, adapter: float | None) -> float | None:
    return None if base is None or adapter is None else adapter - base


def _resolve_device(requested: str) -> str:
    import torch  # noqa: PLC0415

    if requested != "auto":
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load_tokenizer(model: str, revision: str):
    from transformers import AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError(f"{model} has neither a pad token nor an eos token")
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    return tokenizer


def _build_config(args: argparse.Namespace) -> tuple[Any, str]:
    from halo.model_loading.model_preparation import apply_family_patches, resolve_build_config  # noqa: PLC0415

    config = resolve_build_config(args.model, revision=args.revision, trust_remote_code=False)
    pin_time_step_limit(config)
    return config, apply_family_patches(config, args.attn_implementation)


def _load_base_model(args: argparse.Namespace, *, excuse_task_head: bool = True, text_only: bool = False):
    """Load the pinned base through Halo's native path, with a fresh config per call."""
    from halo.model_loading.dtype import DTYPE_BY_NAME  # noqa: PLC0415
    from halo.model_loading.finalization import finalize_loaded_model  # noqa: PLC0415
    from halo.model_loading.model_preparation import auto_load_model  # noqa: PLC0415

    config, backend = _build_config(args)
    model = auto_load_model(
        args.model,
        config=config,
        revision=args.revision,
        attn_implementation=backend,
        dtype=DTYPE_BY_NAME[args.dtype],
        trust_remote_code=False,
        text_only=text_only,
        excuse_task_head=excuse_task_head,
    )
    model.to(device=args.device)
    finalize_loaded_model(model)
    verify_time_step_limit(model)
    model.config.use_cache = True
    model.eval()
    return model


def _load_adapter_model(args: argparse.Namespace):
    """Load a fresh base and apply the adapter to it, so the base arm's tensors are untouched."""
    from halo.checkpoint.tools.adapter_merge import apply_adapter, load_base_for_adapter  # noqa: PLC0415

    base = load_base_for_adapter(
        str(Path(args.adapter)),
        args.model,
        lambda path, *, excuse_task_head, text_only=False: _load_base_model(
            args, excuse_task_head=excuse_task_head, text_only=text_only
        ),
        excuse_task_head=False,
        log=lambda message: _stderr(f"[adapter] {message}"),
    )
    model = apply_adapter(
        str(Path(args.adapter)),
        base.model,
        adapter_processor=None,
        base_processor=None,
        log=lambda message: _stderr(f"[adapter] {message}"),
    )
    model.to(device=args.device)
    verify_time_step_limit(model)
    model.config.use_cache = True
    model.eval()
    return model


def _release_model() -> None:
    import torch  # noqa: PLC0415

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _predict_arm(
    arm: Mapping,
    state: journal.ArmProgress | None,
    rows: Sequence[dict],
    *,
    load_model,
    tokenizer,
    args: argparse.Namespace,
    device: str,
    progress: journal.EvaluationJournal | None,
    batch_size: int,
) -> list[dict]:
    """Reuse the journaled prefix and generate only the rows it does not hold."""
    predictions = list(state.rows) if state is not None else []
    start = len(predictions)
    if start == len(rows):
        return predictions
    model = load_model()
    try:
        generated = run_arm(
            arm,
            model,
            tokenizer,
            rows[start:],
            device=device,
            max_length=args.max_length,
            max_new_tokens=args.max_new_tokens,
            use_cache=getattr(args, "use_cache", True),
            start=start,
            total=len(rows),
            batch_size=batch_size if progress is not None else None,
            progress=progress,
        )
    finally:
        del model
        _release_model()
    predictions.extend(generated)
    return predictions


def _finalize_arm(
    arm_name: str,
    arm: Mapping,
    predictions: Sequence[Mapping],
    rows: Sequence[dict],
    output: Path,
    progress: journal.EvaluationJournal | None,
    report: Mapping | None = None,
) -> dict:
    """Score one arm and write its final files, refusing to overwrite different raw predictions."""
    report = score.evaluate(rows, predictions) if report is None else dict(report)
    if progress is None:
        write_jsonl(output / f"{arm_name}.predictions.jsonl", predictions)
        write_json(output / f"{arm_name}.score.json", {"arm": arm, "report": report})
    else:
        journal.write_jsonl_once(output / f"{arm_name}.predictions.jsonl", predictions)
        journal.write_json_once(output / f"{arm_name}.score.json", {"arm": arm, "report": report})
        progress.mark_complete(arm_name, predictions)
    return report


def run(args: argparse.Namespace) -> dict:
    """Load each arm in turn, generate, score and write the comparison."""
    all_rows = load_jsonl(Path(args.data) / f"{args.split}.jsonl")
    verify_rows(all_rows)
    limit = getattr(args, "limit", None)
    rows = all_rows[:limit] if limit else all_rows
    adapter_config = validate_adapter(Path(args.adapter), args.model, args.revision)
    device = _resolve_device(args.device)
    args.device = device
    import torch  # noqa: PLC0415

    torch.manual_seed(args.seed)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    settings = shared_settings(args, device=device)
    base_arm, adapter_arm = make_arms(settings, args.adapter)
    differences = arm_differences(base_arm, adapter_arm)
    if differences:
        raise ValueError(f"the arms differ on {differences}, not only by the adapter")
    save_every = getattr(args, "save_every", None)
    resume = getattr(args, "resume", False)
    reuse_base = getattr(args, "reuse_base", None)
    use_cache = getattr(args, "use_cache", True)
    if reuse_base and (save_every or resume):
        raise journal.JournalError(
            "--reuse-base and --save-every/--resume are alternative shortcuts; "
            "resume the journal or point --reuse-base at a complete base arm, not both"
        )

    progress = None
    if save_every or resume:
        progress = journal.EvaluationJournal(output / "resume")
        if not progress.exists:
            _refuse_existing_results(output)

    tokenizer = _load_tokenizer(args.model, args.revision)
    _stderr(
        f"[eval] {len(rows)} {args.split} rows, {args.model}@{args.revision}, "
        f"{args.attn_implementation} on {device}, adapter {Path(args.adapter)}"
    )

    base_state = None
    adapter_state = None
    batch_size = save_every or DEFAULT_SAVE_EVERY
    if progress is not None:
        identity = evaluation_identity(
            settings,
            rows,
            Path(args.adapter),
            journal.template_digest(tokenizer),
            use_cache=use_cache,
        )
        progress.open(identity, resume=resume)
        row_ids = [row["id"] for row in rows]
        base_state = progress.load_arm("base", row_ids)
        adapter_state = progress.load_arm("adapter", row_ids)
        _stderr(
            f"[resume] {progress.root}: base {len(base_state.rows)}/{len(rows)} rows, "
            f"adapter {len(adapter_state.rows)}/{len(rows)} rows"
        )

    if reuse_base:
        prior = Path(reuse_base)
        receipt = json.loads((prior / "base.score.json").read_text(encoding="utf-8"))
        if receipt["arm"] != base_arm:
            raise ValueError("the saved base arm does not match the requested settings")
        base_predictions = load_jsonl(prior / "base.predictions.jsonl")
        if len(base_predictions) != len(rows) or [row["id"] for row in base_predictions] != [
            row["id"] for row in rows
        ]:
            raise ValueError("the saved base predictions do not cover the requested split in order")
        base_report = score.evaluate(rows, base_predictions)
        if base_report != receipt["report"]:
            raise ValueError("the saved predictions do not reproduce the reported base score")
        _stderr(f"[eval] reusing the verified base arm from {prior}")
        base_report = _finalize_arm("base", base_arm, base_predictions, rows, output, progress, report=base_report)
    else:
        base_predictions = _predict_arm(
            base_arm,
            base_state,
            rows,
            load_model=lambda: _load_base_model(args, excuse_task_head=False),
            tokenizer=tokenizer,
            args=args,
            device=device,
            progress=progress,
            batch_size=batch_size,
        )
        base_report = _finalize_arm("base", base_arm, base_predictions, rows, output, progress)

    adapter_predictions = _predict_arm(
        adapter_arm,
        adapter_state,
        rows,
        load_model=lambda: _load_adapter_model(args),
        tokenizer=tokenizer,
        args=args,
        device=device,
        progress=progress,
        batch_size=batch_size,
    )
    adapter_report = _finalize_arm("adapter", adapter_arm, adapter_predictions, rows, output, progress)

    comparison = compare_reports(
        base_report,
        adapter_report,
        base_predictions=base_predictions,
        adapter_predictions=adapter_predictions,
        differences=differences,
    )
    comparison["run"] = {
        "base": base_arm,
        "adapter": adapter_arm,
        "adapter_config": adapter_config,
        "rows": len(rows),
        "full_split": len(rows) == len(all_rows),
        "gaming_check": score.gaming_check(rows),
    }
    if not comparison["same_prompts"]:
        raise RuntimeError("the two arms did not see byte-identical tokenized prompts")
    if comparison["arm_differences"]:
        raise RuntimeError(f"the arms differ on {comparison['arm_differences']}, not only by the adapter")
    if progress is None:
        write_json(output / "comparison.json", comparison)
    else:
        journal.write_json_once(output / "comparison.json", comparison)
    return comparison


def _add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--data", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--split", default=DEFAULT_SPLIT, choices=sorted(corpus.SPLIT_FAMILIES))
    parser.add_argument("--adapter", required=True, help="The saved PEFT adapter directory to compare.")
    parser.add_argument("--attn-implementation", default=DEFAULT_ATTN_IMPLEMENTATION)
    parser.add_argument(
        "--dtype", default=DEFAULT_DTYPE, choices=("bfloat16", "bf16", "float16", "fp16", "float32", "fp32")
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--max-new-tokens", type=int, default=DEFAULT_MAX_NEW_TOKENS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--limit", type=int, default=None, help="Score only the first N rows; a smoke check, not a result."
    )
    parser.add_argument("--no-thinking", action="store_true", help="Use the NVIDIA template’s non-thinking mode.")
    parser.add_argument("--no-cache", dest="use_cache", action="store_false", help="Disable the generation KV cache.")
    parser.set_defaults(use_cache=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the one command."""
    parser = argparse.ArgumentParser(description=__doc__)
    _add_common_arguments(parser)
    parser.add_argument("--output", type=Path, help="Directory for predictions, scores and comparison.json.")
    parser.add_argument(
        "--reuse-base", type=Path, help="Reuse a complete base arm with matching settings and encoded prompts."
    )
    parser.add_argument(
        "--save-every",
        type=int,
        default=None,
        metavar="N",
        help="Write an immutable batch every N rows so a preempted run can resume; needs --output.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue the journal in --output; refuses a changed identity, gap, duplicate or truncation.",
    )
    parser.add_argument("--plan", action="store_true", help="Print the two arm configurations and exit; needs no GPU.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the plan check or the base/adapter comparison."""
    args = parse_args(argv)
    if args.max_length < 1 or args.max_new_tokens < 1:
        raise SystemExit("--max-length and --max-new-tokens must be positive")
    if args.limit is not None and args.limit < 1:
        raise SystemExit("--limit must be positive")
    if args.save_every is not None and args.save_every < 1:
        raise SystemExit("--save-every must be positive")
    if args.resume and args.output is None:
        raise SystemExit("--resume requires --output")
    if args.reuse_base and (args.save_every or args.resume):
        raise SystemExit("--reuse-base cannot be combined with --save-every or --resume")
    try:
        if args.plan:
            sys.stdout.write(json.dumps(build_plan(args), indent=2, sort_keys=True) + "\n")
            return
        if args.output is None:
            raise SystemExit("--output is required unless --plan is set")
        args.output.mkdir(parents=True, exist_ok=True)
        comparison = run(args)
    except journal.JournalError as error:
        raise SystemExit(f"journal: {error}") from error
    summary = {
        "metrics": comparison["metrics"],
        "quality_gate": comparison["quality_gate"],
        "changed_row_count": comparison["changed_row_count"],
        "value_fixes": comparison["value_fixes"],
        "citation_fixes": comparison["citation_fixes"],
        "same_prompts": comparison["same_prompts"],
        "arm_differences": comparison["arm_differences"],
        "output": str(args.output),
    }
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
