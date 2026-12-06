"""Score a base model or LoRA adapter against frozen scope question rows."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from itertools import batched
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from scoring import outcome, pair_metrics

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MAX_SEED = 2**32 - 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base-model", default=MODEL)
    parser.add_argument("--base-revision", default=None)
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--expected-sha256", help="fail unless the dataset bytes match this SHA-256")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if not 0 <= args.seed <= MAX_SEED:
        parser.error(f"--seed must be between 0 and {MAX_SEED}")
    if not args.dataset.is_file():
        parser.error(f"dataset does not exist: {args.dataset}")
    dataset_sha256 = hashlib.sha256(args.dataset.read_bytes()).hexdigest()
    if args.expected_sha256 and dataset_sha256 != args.expected_sha256:
        parser.error(
            f"dataset digest mismatch: expected {args.expected_sha256}, got {dataset_sha256}; "
            "the eval rows are not the pinned version"
        )
    rows = [json.loads(line) for line in args.dataset.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit]
    if not rows:
        parser.error("dataset must contain at least one row")

    base_revision = args.base_revision or None
    if base_revision is None and args.base_model == MODEL:
        base_revision = REVISION
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, revision=base_revision, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        revision=base_revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    by_operation = {}
    row_ids = []
    results = []
    with args.output.open("w", encoding="utf-8") as output, torch.inference_mode():
        for group in batched(rows, args.batch_size):
            inputs = tokenizer.apply_chat_template(
                [row["messages"] for row in group],
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
            ).to(model.device)
            generated = model.generate(**inputs, max_new_tokens=32, do_sample=False)
            responses = tokenizer.batch_decode(
                generated[:, inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
            for row, response in zip(group, responses, strict=True):
                result = outcome(row["answer"], response, row.get("restricted_values", []))
                counts[result] += 1
                by_operation.setdefault(row["operation"], Counter())[result] += 1
                row_ids.append(row["id"])
                results.append(result)
                output.write(
                    json.dumps({"id": row["id"], "answer": row["answer"], "response": response, "outcome": result})
                    + "\n"
                )

    summary = {
        "model": args.base_model,
        "revision": base_revision,
        "adapter": args.adapter,
        "seed": args.seed,
        "decoding": "greedy",
        "dataset": str(args.dataset),
        "dataset_sha256": dataset_sha256,
        "n": len(rows),
        "counts": counts,
        "by_operation": by_operation,
    }
    summary.update(pair_metrics(row_ids, results))
    if torch.cuda.is_available():
        summary["gpu"] = torch.cuda.get_device_name(0)
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    sys.stdout.write(json.dumps(summary) + "\n")


if __name__ == "__main__":
    main()
