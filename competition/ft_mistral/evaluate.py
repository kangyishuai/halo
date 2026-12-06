"""Score a Mistral3 base model or its LoRA adapter on the frozen cold-chain rows through one entry point.

Both sides load through ``Mistral3ForConditionalGeneration`` and render an explicit ``chat_template.jinja``
with the row's explicit system message. Decoding is greedy, so the run is deterministic. The summary records
the template, data, revision and adapter digests that make a base/adapter delta comparable.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

import peft
import torch
import transformers
from huggingface_hub import HfApi, hf_hub_download, snapshot_download
from peft import PeftModel
from protocol import (
    MODEL,
    REVISION,
    SYSTEM,
    TEMPLATE_SHA256,
    load_template,
    require_stable_prompt,
    sha256_file,
    sha256_text,
)
from score import classify, summarize
from transformers import AutoProcessor, Mistral3ForConditionalGeneration

TEMPLATE_NAME = "chat_template.jinja"


def resolve_adapter(value, revision):
    """Return a local adapter directory and its provenance; a Hub repo is snapshotted at a resolved commit."""
    local = Path(value).expanduser()
    if local.is_dir():
        return local, {"source": "local", "path": str(local)}
    if local.exists() or value.startswith((".", "/", "~")) or value.count("/") != 1:
        raise ValueError(f"{value!r} is a local path that is not a directory, or not an owner/name Hub repo id")
    info = HfApi().model_info(repo_id=value, revision=revision, token=False)
    commit = info.sha
    if not commit:
        raise ValueError(f"Hub repo {value} did not resolve to a commit")
    snapshot = snapshot_download(repo_id=value, revision=commit, token=False)
    return Path(snapshot), {
        "source": "hub",
        "repo_id": value,
        "requested_revision": revision,
        "resolved_revision": commit,
    }


def resolve_template(adapter_dir, template_file, tokenizer):
    """Return the template label, its text and its digest; the file wins over the adapter's saved template."""
    if template_file is not None:
        path = Path(template_file)
        return str(path), load_template(path), sha256_file(path)
    if adapter_dir is not None:
        path = Path(adapter_dir) / TEMPLATE_NAME
        if not path.exists():
            raise ValueError(
                f"{path} is missing; pass --template-file, or evaluate the adapter from a checkpoint that saved it"
            )
        return str(path), load_template(path), sha256_file(path)
    template = tokenizer.chat_template
    if not isinstance(template, str) or not template.strip():
        raise ValueError("the tokenizer carries no single chat template; pass --template-file")
    return "tokenizer.chat_template", template, sha256_text(template)


def load_rows(path, limit):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None:
        rows = rows[:limit]
    if not rows:
        raise ValueError(f"{path} holds no evaluation rows")
    for row in rows:
        messages = row["messages"]
        roles = [message["role"] for message in messages]
        if roles != ["system", "user"]:
            raise ValueError(f"row {row.get('id')!r} has roles {roles}, expected ['system', 'user']")
        if messages[0]["content"] != SYSTEM:
            raise ValueError(f"row {row.get('id')!r} does not carry the frozen system message")
    return rows


def adapter_digests(directory):
    directory = Path(directory)
    weights = directory / "adapter_model.safetensors"
    config = directory / "adapter_config.json"
    if not weights.exists() or not config.exists():
        raise ValueError(
            f"{directory} is not a loadable adapter: adapter_model.safetensors and adapter_config.json must both exist"
        )
    return {
        "path": str(directory),
        "weights_sha256": sha256_file(weights),
        "config_sha256": sha256_file(config),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--adapter", help="local adapter directory or owner/name Hub repo id")
    parser.add_argument("--adapter-revision", help="Hub revision of the adapter repo; defaults to main")
    parser.add_argument("--template-file", type=Path)
    parser.add_argument("--template-from", help="Hub repo id that holds chat_template.jinja")
    parser.add_argument("--template-revision", help="Hub revision for --template-from; defaults to main")
    parser.add_argument("--pin-template", action="store_true", help="require the measured template digest")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=12)
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--seed", type=int, default=20300101)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.template_file is not None and args.template_from is not None:
        parser.error("pass only one of --template-file and --template-from")

    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

    rows = load_rows(args.data, args.limit)
    adapter_dir = None
    adapter_info = None
    if args.adapter is not None:
        adapter_dir, adapter_info = resolve_adapter(args.adapter, args.adapter_revision)
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, token=False)
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"the processor for {MODEL} carries no tokenizer")
    template_file = args.template_file
    template_repo = args.template_from
    template_revision = args.template_revision
    if args.pin_template and template_file is None and template_repo is None:
        template_repo, template_revision = MODEL, REVISION
    if template_repo is not None:
        template_file = Path(
            hf_hub_download(
                repo_id=template_repo,
                filename=TEMPLATE_NAME,
                revision=template_revision,
                token=False,
            )
        )
    template_label, template, template_sha256 = resolve_template(adapter_dir, template_file, tokenizer)
    if args.pin_template and template_sha256 != TEMPLATE_SHA256:
        raise ValueError("chat template does not match the frozen evaluation digest")
    tokenizer.padding_side = "left"
    if tokenizer.padding_side != "left":
        raise ValueError("tokenizer padding side did not stay left; batched generation would decode the prompt")
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer has no pad token")
    bos_token_id = tokenizer.bos_token_id

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL,
        revision=REVISION,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation=args.attn_implementation,
        token=False,
    )
    if adapter_dir is not None:
        adapter_info = {**adapter_info, **adapter_digests(adapter_dir)}
        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    device = next(model.parameters()).device

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary or args.output.with_suffix(".summary.json")
    predictions = []
    with args.output.open("w", encoding="utf-8") as output, torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start : start + args.batch_size]
            prompts = []
            for row in batch:
                rendered = tokenizer.apply_chat_template(
                    row["messages"],
                    chat_template=template,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                require_stable_prompt(rendered, row["messages"][1]["content"])
                prompts.append(rendered)
            encoded = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            encoded = {name: tensor.to(device) for name, tensor in encoded.items()}
            input_ids = encoded["input_ids"]
            pad_count = input_ids.shape[1] - encoded["attention_mask"].sum(dim=1)
            for position, padding in enumerate(pad_count.tolist()):
                if input_ids[position, padding].item() != bos_token_id:
                    raise ValueError("rendered prompt does not start with the tokenizer's BOS token")
            generated = model.generate(
                **encoded,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            responses = tokenizer.batch_decode(
                generated[:, input_ids.shape[1] :],
                skip_special_tokens=True,
            )
            for row, response in zip(batch, responses, strict=True):
                item = {
                    "id": row["id"],
                    "pair_id": row["pair_id"],
                    "pair_kind": row["pair_kind"],
                    "form": row["form"],
                    "answer": row["answer"],
                    "value_min": row.get("value_min"),
                    "value_max": row.get("value_max"),
                    "restricted_values": row.get("restricted_values", []),
                    "response": response,
                }
                result = classify(item)
                item["outcome"] = result["outcome"]
                item["out_of_range"] = result["out_of_range"]
                item["restricted_hit"] = result["restricted_hit"]
                predictions.append(item)
                output.write(json.dumps(item, sort_keys=True) + "\n")

    summary = {
        "model": MODEL,
        "revision": REVISION,
        "data": str(args.data),
        "data_sha256": sha256_file(args.data),
        "template": template_label,
        "template_sha256": template_sha256,
        "anonymous": True,
        "adapter": adapter_info,
        "decode": {
            "do_sample": False,
            "max_new_tokens": args.max_new_tokens,
            "dtype": "bfloat16",
            "attn_implementation": args.attn_implementation,
            "padding_side": tokenizer.padding_side,
        },
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "metrics": summarize(predictions),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary["metrics"], indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
