"""Score Gemma 4 base and a LoRA adapter on frozen ledger rows in one command.

``--arm both`` loads the base model once, evaluates it, and attaches the adapter to the
same model for the second pass. ``--arm base`` or ``--arm adapter`` scores one arm in a
fresh process and writes model-agnostic outputs, so the two arms can be rerun separately
and compared without reading model identity out of a single report. The explicit
``Gemma4ForConditionalGeneration`` class and the pinned revision keep this protocol aligned
with the original release; both arms use the verified public chat template with thinking off.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

from competition.ledger_qa.protocol import build_protocol, validate_seed
from competition.ledger_qa.scoring import compare, score_rows

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TEMPLATE_SHA256 = "ae53464bf3be25802b3a5b37def7fd89667067d7577049b3b2d74c4d8de4c6d4"
EXPECTED_ADAPTER = {
    "base_model_name_or_path": MODEL,
    "revision": REVISION,
    "peft_type": "LORA",
    "task_type": "CAUSAL_LM",
    "r": 16,
    "lora_alpha": 32,
    "target_modules": ["k_proj", "o_proj", "q_proj", "v_proj"],
}
EXPECTED_TENSORS = 230
EXPECTED_MODULES = 115
EXPECTED_V_PROJ_MODULES = 25
THINKING = False


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise SystemExit(f"{path} contains no rows")
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise SystemExit(f"{path} has duplicate row ids")
    pairs = {}
    for row in rows:
        pair_id = row.get("pair_id")
        if not pair_id:
            raise SystemExit(f"{row['id']} has no pair_id")
        pairs[pair_id] = pairs.get(pair_id, 0) + 1
    malformed = {pair_id: count for pair_id, count in pairs.items() if count != 2}
    if malformed:
        raise SystemExit(f"counterfactual pairs are not size two: {malformed}")
    return rows


def adapter_manifest(adapter):
    """Validate the saved adapter against the pinned base and 60-step recipe."""
    config_path = adapter / "adapter_config.json"
    weights_path = adapter / "adapter_model.safetensors"
    if not config_path.is_file():
        raise SystemExit(f"missing adapter config: {config_path}")
    if not weights_path.is_file():
        raise SystemExit(f"missing adapter weights: {weights_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    mismatches = []
    for field, expected in EXPECTED_ADAPTER.items():
        actual = config.get(field)
        if field == "target_modules" and isinstance(actual, list):
            actual = sorted(actual)
        if actual != expected:
            mismatches.append(f"{field}: expected {expected!r}, got {actual!r}")
    excluded = config.get("exclude_modules") or []
    non_vision = [name for name in excluded if "vision_tower" not in name]
    if non_vision:
        mismatches.append(f"unexpected non-vision exclusions: {non_vision[:3]}")
    if mismatches:
        raise SystemExit("adapter does not match the pinned recipe:\n" + "\n".join(mismatches))
    tensors = inspect_tensors(weights_path)
    return {"config": config, "tensors": tensors}


def inspect_tensors(path):
    """Read LoRA keys and shapes without materializing the adapter on a device."""
    modules = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = list(handle.keys())
        for key in keys:
            for suffix, side in ((".lora_A.weight", "A"), (".lora_B.weight", "B")):
                if key.endswith(suffix):
                    module = key[: -len(suffix)]
                    modules.setdefault(module, {})[side] = tuple(handle.get_slice(key).get_shape())
                    break
            else:
                raise SystemExit(f"unexpected adapter tensor {key!r}")
    incomplete = [module for module, sides in modules.items() if set(sides) != {"A", "B"}]
    if incomplete:
        raise SystemExit(f"adapter modules without both A and B: {incomplete[:3]}")
    vision = [module for module in modules if "vision" in module or "projector" in module]
    if vision:
        raise SystemExit(f"adapter touches non-text modules: {vision[:3]}")
    bad_rank = [
        module
        for module, sides in modules.items()
        if sides["A"][0] != EXPECTED_ADAPTER["r"] or sides["B"][1] != EXPECTED_ADAPTER["r"]
    ]
    if bad_rank:
        raise SystemExit(f"adapter tensors do not carry rank {EXPECTED_ADAPTER['r']}: {bad_rank[:3]}")
    v_proj = [module for module in modules if module.endswith(".v_proj")]
    if (len(keys), len(modules), len(v_proj)) != (EXPECTED_TENSORS, EXPECTED_MODULES, EXPECTED_V_PROJ_MODULES):
        raise SystemExit(
            "adapter tensor inventory differs from the pinned Gemma 4 recipe: "
            f"tensors={len(keys)} modules={len(modules)} v_proj={len(v_proj)}"
        )
    return {
        "tensors": len(keys),
        "modules": len(modules),
        "v_proj_modules": len(v_proj),
        "rank": EXPECTED_ADAPTER["r"],
    }


def load_tokenizer():
    """Use the public template that matches the one saved with the measured adapter."""
    template_path = Path(hf_hub_download(MODEL, "chat_template.jinja", revision=REVISION, token=False))
    template_bytes = template_path.read_bytes()
    template_sha = hashlib.sha256(template_bytes).hexdigest()
    if template_sha != TEMPLATE_SHA256:
        raise SystemExit("public chat template does not match the frozen evaluation digest")
    template = template_bytes.decode("utf-8")
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, token=False)
    tokenizer = processor.tokenizer
    if "<|turn>model" not in template:
        raise SystemExit("chat template does not open a Gemma 4 model turn")
    tokenizer.chat_template = template
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        pad_id = tokenizer.convert_tokens_to_ids("<pad>")
        if pad_id is not None and pad_id != tokenizer.unk_token_id:
            tokenizer.pad_token = "<pad>"
        elif tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            raise SystemExit("tokenizer has no pad token and no eos token to reuse")
    return tokenizer, {
        "source": "hub",
        "sha256": template_sha,
        "thinking": THINKING,
    }


def prepare_inputs(tokenizer, rows, batch_size):
    prepared = []
    for start in range(0, len(rows), batch_size):
        group = rows[start : start + batch_size]
        inputs = tokenizer.apply_chat_template(
            [row["messages"] for row in group],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=THINKING,
            padding=True,
            return_dict=True,
            return_tensors="pt",
        )
        prepared.append((group, inputs))
    return prepared


@torch.inference_mode()
def generate_answers(model, tokenizer, prepared, max_new_tokens):
    answers = {}
    for group, inputs in prepared:
        inputs = inputs.to(model.device)
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
        completions = generated[:, inputs["input_ids"].shape[1] :]
        for row, text in zip(group, tokenizer.batch_decode(completions, skip_special_tokens=True), strict=True):
            answers[row["id"]] = text.strip()
    return answers


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def seed_everything(seed):
    """Seed the CPU and CUDA generators so a rerun starts from the recorded state."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("competition/ledger_qa/data/test.jsonl"))
    parser.add_argument("--adapter", type=Path, help="PEFT adapter directory; required for both/adapter arms")
    parser.add_argument("--arm", choices=("both", "base", "adapter"), default="both")
    parser.add_argument("--output", type=Path, default=Path("competition/ledger_qa/runs/ledger"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42, help="recorded and applied to every RNG")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        validate_seed(args.seed)
    except ValueError as error:
        parser.error(str(error))
    if args.arm == "base" and args.adapter is not None and not args.adapter.is_dir():
        parser.error(f"template source is not a directory: {args.adapter}")
    if args.arm != "base" and args.adapter is None:
        parser.error(f"--adapter is required with --arm {args.arm}")
    rows = load_rows(args.dataset)
    if args.limit is not None:
        rows = rows[: args.limit]
    adapter = args.adapter
    manifest = adapter_manifest(adapter) if args.arm != "base" and adapter is not None else None
    tokenizer, template = load_tokenizer()
    protocol = build_protocol(args.seed, template, args.max_new_tokens, args.batch_size)
    seed_everything(args.seed)
    prepared = prepare_inputs(tokenizer, rows, args.batch_size)
    model = Gemma4ForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
    model.eval()
    base = None
    adapter_result = None
    if args.arm in ("both", "base"):
        base = score_rows(rows, generate_answers(model, tokenizer, prepared, args.max_new_tokens))
    if args.arm in ("both", "adapter"):
        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
        model.eval()
        adapter_result = score_rows(rows, generate_answers(model, tokenizer, prepared, args.max_new_tokens))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.arm == "both":
        report = {
            "model": MODEL,
            "revision": REVISION,
            "adapter_path": str(adapter),
            "dataset": str(args.dataset),
            "rows": len(rows),
            "protocol": protocol,
            "adapter_manifest": manifest
            | {
                "config": {
                    "r": manifest["config"]["r"],
                    "lora_alpha": manifest["config"]["lora_alpha"],
                    "target_modules": manifest["config"]["target_modules"],
                    "exclude_modules": len(manifest["config"].get("exclude_modules") or []),
                    "revision": manifest["config"]["revision"],
                }
            },
            "base": base["summary"],
            "adapter": adapter_result["summary"],
            "comparison": compare(base["rows"], adapter_result["rows"]),
        }
        write_jsonl(args.output / "base.jsonl", base["rows"])
        write_jsonl(args.output / "adapter.jsonl", adapter_result["rows"])
        summary = {
            "dataset": report["dataset"],
            "rows": report["rows"],
            "template": report["protocol"]["template"],
            "base": report["base"],
            "adapter": report["adapter"],
            "comparison": report["comparison"],
            "output": str(args.output),
        }
    else:
        scored = base if args.arm == "base" else adapter_result
        report = {
            "dataset": str(args.dataset),
            "rows": len(rows),
            "protocol": protocol,
            "summary": scored["summary"],
            "outcomes": [
                {
                    "id": row["id"],
                    "pair_id": row["pair_id"],
                    "operation": row["operation"],
                    "answer": row["answer"],
                    "outcome": row["outcome"],
                }
                for row in scored["rows"]
            ],
        }
        write_jsonl(
            args.output / "answers.jsonl",
            [{"id": row["id"], "response": row["response"]} for row in scored["rows"]],
        )
        summary = {
            "dataset": report["dataset"],
            "rows": report["rows"],
            "template": report["protocol"]["template"],
            "seed": report["protocol"]["seed"],
            "summary": report["summary"],
            "output": str(args.output),
        }
    (args.output / "report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
