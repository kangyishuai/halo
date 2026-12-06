"""Score one Muse Glimmer model, with or without a LoRA adapter, on the frozen archive test split.

The base model and an adapter are scored by the same command; ``--adapter`` is the only model-parameter
difference. The pinned chat template is rendered for both, greedy decoding is the default, and only the
final ``to=user`` segment is parsed. ``--output`` gets one JSONL row per item and a sidecar summary that
``score.py compare`` checks for identical input, template and decode settings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import protocol
import score
import torch
from peft import PeftModel
from transformers import AutoTokenizer, MuseGlimmerForConditionalGeneration, set_seed

EOT = "<|eot|>"


def sha256_bytes(data: bytes) -> str:
    """Return the lowercase SHA-256 of bytes."""
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """Return the lowercase SHA-256 of a file."""
    return sha256_bytes(Path(path).read_bytes())


def _load_model(args: argparse.Namespace):
    """Load the tokenizer and the composite model, then attach an adapter when asked."""
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left", token=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    dtype = getattr(torch, args.dtype)
    model = MuseGlimmerForConditionalGeneration.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=dtype,
        device_map={"": args.device},
        attn_implementation=args.attn_implementation,
        token=False,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    return tokenizer, model


def _decode(tokenizer, token_ids, pad_token_id: int) -> str:
    """Decode generated ids, dropping padding after the first pad token."""
    values = token_ids.tolist()
    if pad_token_id in values:
        values = values[: values.index(pad_token_id)]
    return tokenizer.decode(values, skip_special_tokens=False)


def _eos_ids(tokenizer) -> list[int]:
    """Return every token that ends a turn, without duplicate ids."""
    candidates = [tokenizer.eos_token_id, tokenizer.get_vocab().get(EOT)]
    values = []
    for candidate in candidates:
        if isinstance(candidate, int) and candidate >= 0 and candidate not in values:
            values.append(candidate)
    return values


def _generate(args: argparse.Namespace, tokenizer, model, rows: list[dict], template: str) -> list[dict]:
    """Generate and parse one completion per row."""
    predictions = []
    eos_ids = _eos_ids(tokenizer)
    pad_token_id = tokenizer.pad_token_id
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            group = rows[start : start + args.batch_size]
            prompts = [row["messages"][:-1] for row in group]
            inputs = tokenizer.apply_chat_template(
                prompts,
                chat_template=template,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
                reasoning_effort=args.reasoning_effort,
            )
            device = next(model.parameters()).device
            inputs = {name: value.to(device) for name, value in inputs.items()}
            generation = {
                "max_new_tokens": args.max_new_tokens,
                "eos_token_id": eos_ids,
                "pad_token_id": pad_token_id,
                "do_sample": args.temperature > 0,
            }
            if args.temperature > 0:
                generation.update(temperature=args.temperature, top_p=args.top_p)
            generated = model.generate(**inputs, **generation)
            prompt_length = inputs["input_ids"].shape[1]
            for row, token_ids in zip(group, generated[:, prompt_length:], strict=True):
                completion = _decode(tokenizer, token_ids, pad_token_id)
                parsed = protocol.parse_response(completion)
                result = score.classify(row, parsed)
                predictions.append(
                    {
                        "id": row["id"],
                        "completion": completion,
                        "thinking": parsed["thinking"],
                        "final": parsed["final"],
                        "outcome": result["outcome"],
                        "error": parsed["error"],
                    }
                )
            sys.stderr.write(f"scored {min(start + args.batch_size, len(rows))}/{len(rows)} rows\n")
            sys.stderr.flush()
    return predictions


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write rows as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    """Parse the evaluation CLI."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("competition/glimmer_archive/data/test.jsonl"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=protocol.MODEL)
    parser.add_argument("--revision", default=protocol.REVISION)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--template", type=Path, default=protocol.TEMPLATE_FILE)
    parser.add_argument("--reasoning-effort", default="low", choices=("low", "medium", "high"))
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float16", "float32"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--attn-implementation", default="sdpa", choices=("sdpa", "flash_attention_2", "eager"))
    parser.add_argument("--limit", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    """Load the model, generate the test completions, score them and write the summary."""
    args = _parse_args()
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    if args.dtype != "float32" and args.device == "cpu":
        raise SystemExit("CPU evaluation needs --dtype float32")
    set_seed(args.seed)
    rows = score.load_jsonl(args.data)
    if args.limit:
        rows = rows[: args.limit]
    template = Path(args.template).read_text(encoding="utf-8")
    tokenizer, model = _load_model(args)
    predictions = _generate(args, tokenizer, model, rows, template)
    _write_jsonl(args.output, predictions)
    mapping = {row["id"]: row["completion"] for row in predictions}
    report = score.summarize(rows, mapping)
    metadata = {
        "model": args.model,
        "revision": args.revision,
        "anonymous": True,
        "adapter": str(args.adapter) if args.adapter else None,
        "template_path": str(args.template),
        "template_sha256": sha256_bytes(template.encode("utf-8")),
        "data_path": str(args.data),
        "data_sha256": file_sha256(args.data),
        "seed": args.seed,
        "reasoning_effort": args.reasoning_effort,
        "decode": {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": args.temperature > 0,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "batch_size": args.batch_size,
            "dtype": args.dtype,
            "attn_implementation": args.attn_implementation,
        },
    }
    summary = {"metadata": metadata, "metrics": report["metrics"], "groups": report["groups"]}
    sidecar = Path(str(args.output) + ".summary.json")
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    sidecar.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(report["metrics"], indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
