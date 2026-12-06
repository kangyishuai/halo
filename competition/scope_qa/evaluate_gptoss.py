"""Score one gpt-oss model on the frozen scope questions, reading only the Harmony ``final`` channel.

The base model and a LoRA adapter are scored by the same command; ``--adapter`` is the only
model-parameter difference. ``--predictions`` rescoring reuses the identical parser and metrics
on a saved prediction file, so the CPU fixtures exercise the scoring path the GPU run uses.
"""

import argparse
import hashlib
import json
import sys
from itertools import batched
from pathlib import Path

import torch
from harmony_scoring import load_rows, parse_completion, score_row, summarize
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

MODEL = "openai/gpt-oss-20b"
REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
PAD_TOKEN_ID = 199999
RETURN_TOKEN_ID = 200002
DEFAULT_TEMPLATE = Path(__file__).with_name("gpt-oss-harmony-2030-01-01.jinja")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_record(score, completion):
    return {
        "id": score.id,
        "operation": score.operation,
        "answer": score.answer,
        "completion": completion,
        "final_text": score.final_text,
        "analysis_text": score.analysis_text,
        "outcome": score.outcome,
        "strict_correct": score.strict_correct,
        "tolerant_correct": score.tolerant_correct,
        "missing_final": score.missing_final,
        "truncated": score.truncated,
        "returned": score.returned,
        "integers": list(score.integers),
        "restricted_hit": score.restricted_hit,
    }


def completion_text(tokenizer, token_ids, pad_token_id):
    values = token_ids.tolist()
    if pad_token_id in values:
        values = values[: values.index(pad_token_id)]
    return tokenizer.decode(values, skip_special_tokens=False)


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = PAD_TOKEN_ID
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation=args.attn_implementation,
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
    model.eval()
    return tokenizer, model


def generate_rows(args, tokenizer, model, rows):
    template = Path(args.template).read_text(encoding="utf-8")
    scores = []
    predictions = []
    with torch.inference_mode():
        for index, group in enumerate(batched(rows, args.batch_size), start=1):
            inputs = tokenizer.apply_chat_template(
                [row["messages"] for row in group],
                chat_template=template,
                tokenize=True,
                add_generation_prompt=True,
                padding=True,
                return_dict=True,
                return_tensors="pt",
                reasoning_effort=args.reasoning_effort,
            )
            inputs = {name: value.to(model.device) for name, value in inputs.items()}
            generation = {
                "max_new_tokens": args.max_new_tokens,
                "eos_token_id": [RETURN_TOKEN_ID, tokenizer.pad_token_id],
                "pad_token_id": tokenizer.pad_token_id,
            }
            if args.temperature > 0:
                generation.update(do_sample=True, temperature=args.temperature, top_p=args.top_p)
            else:
                generation.update(do_sample=False)
            generated = model.generate(**inputs, **generation)
            prompt_length = inputs["input_ids"].shape[1]
            for row, token_ids in zip(group, generated[:, prompt_length:], strict=True):
                raw = token_ids.tolist()
                text = completion_text(tokenizer, token_ids, tokenizer.pad_token_id)
                parsed = parse_completion(text)
                truncated = (
                    len(raw) >= args.max_new_tokens
                    and RETURN_TOKEN_ID not in raw
                    and tokenizer.pad_token_id not in raw
                )
                score = score_row(row, parsed, truncated=truncated)
                scores.append(score)
                predictions.append(prediction_record(score, text))
            sys.stderr.write(f"scored {min(index * args.batch_size, len(rows))}/{len(rows)} rows\n")
            sys.stderr.flush()
    return scores, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="verdict rows with answer/restricted_values")
    parser.add_argument("--out", type=Path, required=True, help="predictions JSONL to write")
    parser.add_argument("--summary", type=Path, help="summary JSON; stdout when omitted")
    parser.add_argument(
        "--predictions", type=Path, help="rescore a saved predictions JSONL instead of loading a model"
    )
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--adapter", default="", help="PEFT adapter directory; empty scores the base model")
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE)
    parser.add_argument("--attn-implementation", default="eager")
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--split", default=None, help="label for the report; defaults to the dataset stem")
    args = parser.parse_args()

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.temperature < 0:
        parser.error("--temperature must be non-negative")
    if args.top_p <= 0 or args.top_p > 1:
        parser.error("--top-p must be in (0, 1]")
    if args.predictions is None and not Path(args.template).is_file():
        parser.error(f"template not found: {args.template}")

    rows = load_rows(args.dataset)
    if args.limit is not None:
        rows = rows[: args.limit]
    summary = {
        "split": args.split or args.dataset.stem,
        "dataset": str(args.dataset),
        "dataset_sha256": file_sha256(args.dataset),
        "seed": args.seed,
        "dtype": "bfloat16",
        "attn_implementation": args.attn_implementation,
        "reasoning_effort": args.reasoning_effort,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
    }

    if args.predictions is not None:
        saved = {str(item["id"]): item for item in load_rows(args.predictions)}
        missing = [str(row.get("id", "")) for row in rows if str(row.get("id", "")) not in saved]
        if missing:
            parser.error(f"predictions are missing {len(missing)} rows, first {missing[0]}")
        predictions = [saved[str(row.get("id", ""))] for row in rows]
        scores = []
        for row, item in zip(rows, predictions, strict=True):
            parsed = parse_completion(item.get("completion", ""))
            scores.append(score_row(row, parsed, truncated=bool(item.get("truncated", False))))
        summary.update(mode="predictions", predictions=str(args.predictions))
    else:
        set_seed(args.seed)
        tokenizer, model = load_model(args)
        scores, predictions = generate_rows(args, tokenizer, model, rows)
        summary.update(
            mode="model",
            model=args.model,
            revision=args.revision,
            adapter=args.adapter or None,
            template=str(args.template),
            template_sha256=file_sha256(args.template),
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for prediction in predictions:
            handle.write(json.dumps(prediction) + "\n")

    summary.update(summarize(scores))
    text = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(text, encoding="utf-8")
    sys.stdout.write(text)


if __name__ == "__main__":
    main()
