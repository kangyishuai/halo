"""Small one-GPU comparison for the tool-table test split.

The default path prints a plan and loads no model. ``--run`` loads Inkling-2-Mini (optionally a PEFT adapter),
renders the row's system/user turn plus its gold tool trace, and generates only the final answer. This is the
final-answer half of the task on one CUDA device; the full structured tool loop runs through ``run_eval.py``
against an OpenAI-compatible server. Neither path is executed by the local audit.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_DATASET = Path(__file__).resolve().parent / "data" / "eval" / "test.jsonl"
DEFAULT_MODEL = "thinkingmachines/Inkling-2-Mini"
DEFAULT_OUTPUT = Path("/tmp/tool-tables-cuda.jsonl")


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", default=None, help="Optional PEFT adapter directory.")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--run", action="store_true", help="Load the model and generate; otherwise print the plan.")
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    rows = load_jsonl(args.dataset)[: args.limit]
    if not rows:
        parser.error("the dataset has no rows")
    if not args.run:
        plan = {
            "model": args.model,
            "adapter": args.adapter,
            "dataset": str(args.dataset),
            "limit": len(rows),
            "gpus": 1,
            "loads_model": False,
            "command": (
                f"PYTHONPATH=competition python3 competition/tool_tables/cuda_compare.py --run "
                f"--model {args.model} --dataset {args.dataset} --limit {args.limit}"
                + (f" --adapter {args.adapter}" if args.adapter else "")
            ),
        }
        sys.stdout.write(json.dumps(plan, indent=2, sort_keys=True) + "\n")
        return
    summary = _run(rows, args)
    sys.stdout.write(json.dumps(summary, indent=2, sort_keys=True) + "\n")


def _run(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    # The GPU stack is intentionally imported only on the --run path, so the plan stays readable on a CPU host.
    import torch  # noqa: PLC0415
    from peft import PeftModel  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map={"": 0},
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    counts: Counter[str] = Counter()
    pair_correct: dict[str, list[bool]] = {}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for row in rows:
            messages = row["messages"][:-1]
            prompt = tokenizer.apply_chat_template(
                messages,
                tools=row["tools"],
                tokenize=False,
                add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(
                    **inputs,
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                )
            response = tokenizer.decode(
                generated[0][inputs["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ).strip()
            correct = response == row["answer"]
            label = row["reference"]["label"]
            counts["rows"] += 1
            counts["correct"] += int(correct)
            counts[label] += 1
            counts[f"{label}_correct"] += int(correct)
            pair_id = row["reference"].get("pair_id")
            if pair_id:
                pair_correct.setdefault(pair_id, []).append(correct)
            output.write(
                json.dumps(
                    {"id": row["id"], "answer": row["answer"], "response": response, "correct": correct},
                    sort_keys=True,
                )
                + "\n"
            )
    complete_pairs = [values for values in pair_correct.values() if len(values) == 2]
    return {
        "model": args.model,
        "adapter": args.adapter,
        "dataset": str(args.dataset),
        "output": str(args.output),
        "rows": counts["rows"],
        "correct": counts["correct"],
        "accuracy": counts["correct"] / counts["rows"],
        "by_label": {
            "answer": {"rows": counts["answer"], "correct": counts["answer_correct"]},
            "refuse": {"rows": counts["refuse"], "correct": counts["refuse_correct"]},
        },
        "pairs": len(complete_pairs),
        "pair_correct": sum(1 for values in complete_pairs if all(values)),
    }


if __name__ == "__main__":
    main()
