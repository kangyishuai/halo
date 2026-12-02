"""CPU preflight for FT-INKLING-FULL-01.

Verifies, without a model, GPU or network, that the frozen kit, data, pins, panel, pair composition and training
config still match the locked plan in ``preregister.json``. Any mismatch exits non-zero and forbids a GPU run.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "competition"))

from build_panel import DEV_RECOVERY_ROWS, RECOVERY_VARIANTS, build as build_panel
from ft_common import (
    PANEL,
    PREREG,
    TOOL_TABLES,
    canonical_line,
    data_digests,
    kit_digest,
    load_jsonl,
    load_prereg,
    require,
    sha256_file,
    sha256_text,
)

SFT_CONFIG = TOOL_TABLES / "sft.yaml"
TRAIN = TOOL_TABLES / "data" / "sft" / "train.jsonl"
DEV = TOOL_TABLES / "data" / "sft" / "dev.jsonl"
TEST = TOOL_TABLES / "data" / "sft" / "test.jsonl"
REFUSAL = "NOT_IN_SCOPE"
CATEGORY_LABELS = {
    "cross_table_arithmetic": {"answer"},
    "unavailable_table": {"refuse"},
    "tool_failure_recovery": set(RECOVERY_VARIANTS),
}


def _reference(row: Mapping[str, Any]) -> Mapping[str, Any]:
    reference = row.get("reference")
    if not isinstance(reference, Mapping):
        raise ValueError(f"row {row.get('id')!r} carries no reference mapping")
    return reference


def _first_call(row: Mapping[str, Any]) -> tuple[str, Any] | None:
    for message in row.get("messages") or []:
        for call in message.get("tool_calls") or []:
            function = call.get("function") or {}
            name = function.get("name")
            arguments = function.get("arguments")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            return str(name), arguments
    return None


def _check_digests(prereg: Mapping[str, Any], errors: list[str], checks: list[str]) -> None:
    require(kit_digest() == prereg["kit"]["sha256"], "competition/tool_tables changed: kit digest differs", errors)
    checks.append("kit digest")

    manifest_path = TOOL_TABLES / "data" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    require(
        sha256_file(manifest_path) == prereg["data"]["manifest_sha256"],
        "the data manifest digest differs from the lock",
        errors,
    )
    for relative, expected in manifest.get("files", {}).items():
        actual = sha256_file(TOOL_TABLES / "data" / relative)
        require(actual == expected, f"data file {relative} digest {actual} != manifest {expected}", errors)
        locked = prereg["data"]["files"].get(relative)
        require(locked == expected, f"data file {relative} is not locked as the manifest records", errors)
    require(
        data_digests() == prereg["data"]["files"],
        "the data digests differ from the lock",
        errors,
    )
    from tool_tables.tables import tables_digest

    require(tables_digest() == prereg["data"]["tables_sha256"], "the in-memory table digest differs from the lock", errors)
    checks.append("data manifest and all seven data files")


def _check_pins(prereg: Mapping[str, Any], errors: list[str], checks: list[str]) -> None:
    from tool_tables import pins

    pairs = {
        "hub_id": pins.MODEL_ID,
        "revision": pins.MODEL_REVISION,
        "chat_template_sha256": pins.CHAT_TEMPLATE_SHA256,
        "response_template_sha256": pins.RESPONSE_TEMPLATE_SHA256,
        "reasoning_effort": pins.REASONING_EFFORT,
        "max_new_tokens": pins.MAX_NEW_TOKENS,
        "max_turns": pins.MAX_TURNS,
        "max_tool_calls_per_turn": pins.MAX_TOOL_CALLS_PER_TURN,
        "max_tool_result_chars": pins.MAX_TOOL_RESULT_CHARS,
    }
    for key, actual in pairs.items():
        require(actual == prereg["model"][key], f"pin {key}: {actual!r} != {prereg['model'][key]!r}", errors)
    checks.append("model, template and parser pins")


def _check_panel(prereg: Mapping[str, Any], errors: list[str], checks: list[str]) -> list[dict[str, Any]]:
    text = PANEL.read_text(encoding="utf-8")
    require(sha256_text(text) == prereg["panel"]["sha256"], "the dev panel digest differs from the lock", errors)
    rows = load_jsonl(PANEL)
    expected_rows, expected_meta = build_panel()
    expected_text = "".join(canonical_line(row) + "\n" for row in expected_rows)
    require(text == expected_text, "the dev panel is not the frozen deterministic selection", errors)
    require(
        expected_meta["panel_sha256"] == prereg["panel"]["sha256"],
        "the rebuilt panel digest differs from the lock",
        errors,
    )
    require(len(rows) == prereg["panel"]["rows"] == 24, f"panel holds {len(rows)} rows, not 24", errors)

    source = {str(row["id"]): row for row in load_jsonl(DEV)}
    train_rows = load_jsonl(TRAIN)
    test_rows = load_jsonl(TEST)
    train_ids = {str(row["id"]) for row in train_rows}
    test_ids = {str(row["id"]) for row in test_rows}
    require(len(train_rows) == prereg["data"]["train_rows"], f"train split holds {len(train_rows)} rows", errors)
    require(len(source) == prereg["data"]["dev_rows"], f"dev split holds {len(source)} rows", errors)
    require(len(test_rows) == prereg["data"]["test_rows"], f"test split holds {len(test_rows)} rows", errors)
    for row in rows:
        row_id = str(row["id"])
        require(row_id in source, f"panel row {row_id} is not in the dev split", errors)
        require(row_id not in train_ids, f"panel row {row_id} is a train row", errors)
        require(row_id not in test_ids, f"panel row {row_id} is a test row", errors)
        require(source.get(row_id) == row, f"panel row {row_id} differs from the frozen dev row", errors)
        require(_reference(row).get("split") == "dev", f"panel row {row_id} is not a dev row", errors)
    checks.append("panel digest, rebuild and source equality")
    return rows


def _check_composition(rows: Sequence[Mapping[str, Any]], prereg: Mapping[str, Any], errors: list[str], checks: list[str]) -> None:
    labels = Counter(str(_reference(row).get("label")) for row in rows)
    pairs: dict[str, list[Mapping[str, Any]]] = {}
    recoveries = []
    for row in rows:
        reference = _reference(row)
        if reference.get("kind") == "recovery":
            recoveries.append(row)
        elif isinstance(reference.get("pair_id"), str):
            pairs.setdefault(str(reference["pair_id"]), []).append(row)
        else:
            errors.append(f"row {row.get('id')} is neither a pair nor a recovery row")

    require(len(pairs) == 8, f"panel holds {len(pairs)} pairs, not 8", errors)
    require(labels["answer"] == 8, f"panel holds {labels['answer']} answer rows, not 8", errors)
    require(labels["refuse"] == 8, f"panel holds {labels['refuse']} refuse rows, not 8", errors)
    require(len(recoveries) == DEV_RECOVERY_ROWS, f"panel holds {len(recoveries)} recovery rows, not 8", errors)
    require(
        set(str(_reference(row).get("label")) for row in recoveries) == set(RECOVERY_VARIANTS),
        "the panel does not cover all seven recovery variants",
        errors,
    )

    for pair_id, group in sorted(pairs.items()):
        require(len(group) == 2, f"pair {pair_id} holds {len(group)} rows", errors)
        if len(group) != 2:
            continue
        answer = next((row for row in group if _reference(row).get("label") == "answer"), None)
        refuse = next((row for row in group if _reference(row).get("label") == "refuse"), None)
        require(answer is not None, f"pair {pair_id} has no answer row", errors)
        require(refuse is not None, f"pair {pair_id} has no refuse row", errors)
        if answer is None or refuse is None:
            continue
        answer_ref, refuse_ref = _reference(answer), _reference(refuse)
        require(answer["messages"][:2] == refuse["messages"][:2], f"pair {pair_id} prompts differ", errors)
        require(_first_call(answer) == _first_call(refuse), f"pair {pair_id} first calls differ", errors)
        require(_first_call(answer) is not None, f"pair {pair_id} has no tool call", errors)
        for key in (
            "kind",
            "split",
            "family",
            "pair_id",
            "operation",
            "operation_kind",
            "first_table",
            "second_table",
            "required_tables",
            "key_column",
            "value_column",
            "key",
        ):
            require(answer_ref.get(key) == refuse_ref.get(key), f"pair {pair_id} disagrees on {key}", errors)
        required = set(answer_ref.get("required_tables") or [])
        require(len(required) == 2, f"pair {pair_id} does not require two tables", errors)
        require(answer_ref.get("operation_kind") in {"sum", "difference"}, f"pair {pair_id} is not cross-table arithmetic", errors)
        answer_active = set(answer_ref.get("active_tables") or [])
        refuse_active = set(refuse_ref.get("active_tables") or [])
        require(required <= answer_active, f"pair {pair_id} answer side misses a required table", errors)
        require(
            len(required - refuse_active) == 1 and len(answer_active) == 3 and len(refuse_active) == 2,
            f"pair {pair_id} refuse side does not omit exactly one required table",
            errors,
        )
        require(str(answer.get("answer")) != REFUSAL, f"pair {pair_id} answer row expects NOT_IN_SCOPE", errors)
        require(str(refuse.get("answer")) == REFUSAL, f"pair {pair_id} refuse row does not expect NOT_IN_SCOPE", errors)
        require(answer_ref.get("error_codes") == [] and refuse_ref.get("error_codes") == [], f"pair {pair_id} carries error codes", errors)

    for row in recoveries:
        reference = _reference(row)
        require(reference.get("kind") == "recovery", f"recovery row {row.get('id')} has the wrong kind", errors)
        require(reference.get("pair_id") is None, f"recovery row {row.get('id')} carries a pair id", errors)
        require(bool(reference.get("error_codes")), f"recovery row {row.get('id')} names no error code", errors)
        require(str(row.get("answer")) != REFUSAL, f"recovery row {row.get('id')} expects a refusal", errors)
        try:
            int(str(row.get("answer")))
        except ValueError:
            errors.append(f"recovery row {row.get('id')} does not expect an integer")

    composition = prereg["panel"]["composition"]
    require(len(pairs) == composition["pairs"], "pair count differs from the lock", errors)
    require(labels["answer"] == composition["cross_table_arithmetic"], "answer count differs from the lock", errors)
    require(labels["refuse"] == composition["unavailable_table"], "refuse count differs from the lock", errors)
    require(len(recoveries) == composition["tool_failure_recovery"], "recovery count differs from the lock", errors)
    require(composition["cancelled_session"] == 0, "the lock claims cancelled-session rows", errors)

    panel_ids = {str(row["id"]) for row in rows}
    remaining = [row for row in load_jsonl(DEV) if str(row["id"]) not in panel_ids]
    remaining_labels = Counter(str(_reference(row).get("label")) for row in remaining)
    require(len(remaining) == 80, f"the confirmation set holds {len(remaining)} rows, not 80", errors)
    require(remaining_labels["answer"] == 40, f"the confirmation set holds {remaining_labels['answer']} answer rows", errors)
    require(remaining_labels["refuse"] == 40, f"the confirmation set holds {remaining_labels['refuse']} refuse rows", errors)
    require(
        not any(_reference(row).get("kind") == "recovery" for row in remaining),
        "the confirmation set still holds recovery rows",
        errors,
    )
    checks.append("8 pairs, 8 answer, 8 refuse and 8 recovery rows")
    checks.append("80-row confirmation set is the rest of dev")


def _check_training_config(prereg: Mapping[str, Any], errors: list[str], checks: list[str]) -> None:
    config = yaml.safe_load(SFT_CONFIG.read_text(encoding="utf-8"))
    if not isinstance(config, Mapping):
        errors.append("sft.yaml does not decode to a mapping")
        return
    expected = {
        "model_name_or_path": prereg["model"]["hub_id"],
        "model_revision": prereg["model"]["revision"],
        "dataset": "competition/tool_tables/data/sft/train.jsonl",
        "conversation_field": "messages",
        "tools_field": "tools",
        "assistant_message_template": "<|message_model|>",
        "train_on_completions_only": True,
        "use_peft": True,
        "lora_r": 16,
        "packing": True,
        "max_length": prereg["training"]["max_length"],
        "per_device_train_batch_size": prereg["training"]["per_device_train_batch_size"],
        "gradient_accumulation_steps": prereg["training"]["gradient_accumulation_steps"],
        "test_size": prereg["training"]["test_size"],
        "seed": prereg["training"]["seed"],
        "data_seed": prereg["training"]["data_seed"],
        "learning_rate": prereg["training"]["learning_rate"],
        "lr_scheduler_type": prereg["training"]["lr_scheduler_type"],
        "warmup_steps": prereg["training"]["warmup_steps"],
        "num_train_epochs": prereg["training"]["num_train_epochs"],
        "save_steps": prereg["training"]["save_steps"],
        "save_total_limit": prereg["training"]["save_total_limit"],
        "save_only_model": prereg["training"]["save_only_model"],
        "report_to": "none",
    }
    for key, value in expected.items():
        require(config.get(key) == value, f"sft.yaml {key}: {config.get(key)!r} != {value!r}", errors)
    require("max_steps" not in config, "sft.yaml carries max_steps; the 60-step budget belongs on the command line", errors)
    require(
        config.get("gradient_checkpointing_kwargs", {}).get("use_reentrant") is True,
        "sft.yaml does not use reentrant gradient checkpointing",
        errors,
    )
    checks.append("training config matches the 60-step plan")


def _check_entrypoints(prereg: Mapping[str, Any], errors: list[str], checks: list[str]) -> None:
    required = [
        TOOL_TABLES / "sft.yaml",
        TOOL_TABLES / "cuda_compare.py",
        TOOL_TABLES / "local_inference.py",
        PREREG.parent / "run.sh",
        PREREG.parent / "tools" / "a800_gate.py",
        PREREG.parent / "tools" / "ledger.py",
        PREREG.parent / "tools" / "test_ledger.py",
        PREREG.parent / "tools" / "peak_from_log.py",
        PREREG.parent / "README.md",
        PREREG.parent / "preregister.json",
        PREREG.parent / "data" / "dev-panel.jsonl",
        PREREG.parent.parent.parent / "scripts" / "training" / "sft.py",
    ]
    for path in required:
        require(path.is_file(), f"required entry point is missing: {path}", errors)
    checks.append("entry points exist")


def _check_commands(errors: list[str], checks: list[str]) -> None:
    run = PREREG.parent / "run.sh"
    text = run.read_text(encoding="utf-8") if run.is_file() else ""
    require("FT_INKLING_EXECUTE" in text, "run.sh has no explicit GPU execution guard", errors)
    require("preflight_guard" in text, "run.sh does not run the preflight before a GPU job", errors)
    require("--max_steps=60" in text, "run.sh does not pass the 60-step budget", errors)
    require("--enable_efficiency_metrics=true" in text, "run.sh does not log the training peak", errors)
    require("--local-files-only" in text, "run.sh does not force the cached checkpoint for evaluation", errors)
    require("--trace free" in text, "run.sh does not use the free-call comparison", errors)
    require("dev-panel.jsonl" in text, "run.sh does not name the frozen panel", errors)
    checks.append("run.sh guard, budget and evaluation arguments")


def _budget_summary(prereg: Mapping[str, Any]) -> dict[str, Any]:
    training = prereg["training"]
    return {
        "optimizer_steps": training["optimizer_steps"],
        "microbatches": training["microbatches"],
        "max_optimizer_step_tokens_upper_bound": training["max_optimizer_step_tokens_upper_bound"],
        "gpu_count": prereg["budget"]["gpu_count"],
        "gpu_type": prereg["budget"]["gpu_type"],
        "max_total_card_hours": prereg["budget"]["max_total_card_hours"],
        "min_total_card_hours": prereg["budget"]["min_total_card_hours"],
        "measured_unknown": True,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="run the full preflight (default)")
    parser.add_argument("--json-out", type=str, default=None)
    args = parser.parse_args(argv)

    errors: list[str] = []
    checks: list[str] = []
    try:
        prereg = load_prereg()
    except (OSError, ValueError) as error:
        raise SystemExit(f"cannot read {PREREG}: {error}") from error

    _check_digests(prereg, errors, checks)
    _check_pins(prereg, errors, checks)
    rows = _check_panel(prereg, errors, checks)
    _check_composition(rows, prereg, errors, checks)
    _check_training_config(prereg, errors, checks)
    _check_entrypoints(prereg, errors, checks)
    _check_commands(errors, checks)

    require(prereg.get("status") == "pre_registered_not_run", "preregister status is not pre_registered_not_run", errors)
    require(prereg.get("gpu_started") is False, "preregister says a GPU was started", errors)
    require(prereg.get("network_used") is False, "preregister says the network was used", errors)
    require(prereg.get("no_kit_modification") is True, "preregister does not assert kit immutability", errors)

    payload = {
        "ok": not errors,
        "task": prereg.get("task"),
        "checks": checks,
        "errors": errors,
        "panel": prereg.get("panel", {}).get("composition"),
        "budget": _budget_summary(prereg),
        "digests": {
            "kit_sha256": prereg.get("kit", {}).get("sha256"),
            "panel_sha256": prereg.get("panel", {}).get("sha256"),
            "test_sha256": prereg.get("data", {}).get("files", {}).get("sft/test.jsonl"),
        },
    }
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    sys.stdout.write(text)
    if args.json_out:
        from pathlib import Path

        Path(args.json_out).write_text(text, encoding="utf-8")
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
