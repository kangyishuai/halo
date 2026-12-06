"""Score the fixed Nemotron holdout with a base model, the released LoRA, or both."""

import argparse
import json
import os
from pathlib import Path
import re
import sys

import evaluate


TEST_SHA = "ca20a0dd7a0475e7361eb5281a974f50ddd9845e3a905b30bad1989eee7e9a97"
ADAPTER_SHA = {
    "adapter_config.json": "5aec95f0643007722f7380abc141d3f8988db78eb60fa07486d92671384a9e59",
    "adapter_model.safetensors": "f8d765e6b969c5e49c27d08dcc9e0df4b8fbfadd9ae02534c271efe660cad309",
}
SEEDS = (20261210, 20261211, 20261212)


def verify_adapter(path):
    for filename, expected in ADAPTER_SHA.items():
        if evaluate.sha256_file(path / filename) != expected:
            raise SystemExit(f"Unexpected adapter digest for {filename}")
    evaluate.validate_adapter(path, evaluate.DEFAULT_MODEL, evaluate.DEFAULT_REVISION)


def single_arm(args, arm_name, rows):
    import torch

    device = evaluate._resolve_device(args.device)
    args.device = device
    torch.manual_seed(args.seed)
    settings = evaluate.shared_settings(args, device=device)
    base, adapter = evaluate.make_arms(settings, args.adapter)
    tokenizer = evaluate._load_tokenizer(args.model, args.revision)
    loader = (
        (lambda: evaluate._load_base_model(args, excuse_task_head=False))
        if arm_name == "base"
        else (lambda: evaluate._load_adapter_model(args))
    )
    arm = base if arm_name == "base" else adapter
    predictions = evaluate._predict_arm(
        arm, None, rows, load_model=loader, tokenizer=tokenizer, args=args,
        device=device, progress=None, batch_size=evaluate.DEFAULT_SAVE_EVERY,
    )
    return evaluate._finalize_arm(arm_name, arm, predictions, rows, args.output, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("base", "adapter", "pair"), default="pair")
    parser.add_argument("--seed", type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--adapter-repo", help="Public Hugging Face adapter, expressed as owner/name.")
    parser.add_argument("--adapter-revision", help="Full commit SHA for the public adapter.")
    parser.add_argument("--data-dir", type=Path, default=evaluate.SCRIPT_DIR / "data")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", action="store_true")
    opt = parser.parse_args()
    remote = opt.adapter_repo is not None or opt.adapter_revision is not None
    if opt.arm == "base" and (remote or opt.adapter_dir):
        parser.error("the base arm takes no adapter")
    if opt.arm != "base" and (bool(opt.adapter_dir) == remote):
        parser.error("choose either --adapter-dir or the pinned public adapter")
    if remote and (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", opt.adapter_repo or "")
        or not re.fullmatch(r"[0-9a-f]{40}", opt.adapter_revision or "")
    ):
        parser.error("the public adapter needs owner/name and a full revision SHA")

    data = opt.data_dir.resolve()
    fixture = data / "test.jsonl"
    if evaluate.sha256_file(fixture) != TEST_SHA:
        raise SystemExit("Unexpected test digest")
    rows = evaluate.load_jsonl(fixture)
    evaluate.verify_rows(rows)
    if len(rows) != 192:
        raise SystemExit("Expected 192 test rows")
    if opt.adapter_dir:
        verify_adapter(opt.adapter_dir)
    if opt.plan:
        print(json.dumps({"arm": opt.arm, "seed": opt.seed, "rows": len(rows), "test_sha256": TEST_SHA,
                          "local_adapter_verified": bool(opt.adapter_dir), "downloaded": False}))
        return
    if opt.out is None or opt.out.resolve().is_relative_to(evaluate.REPO_ROOT):
        parser.error("give a new --out directory outside the checkout")
    opt.out = opt.out.resolve()
    opt.out.mkdir()
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    for variable in ("HF_TOKEN", "HUGGINGFACEHUB_API_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(variable, None)
    adapter = opt.adapter_dir
    if remote:
        from huggingface_hub import hf_hub_download

        adapter = opt.out / "adapter"
        for name in ADAPTER_SHA:
            hf_hub_download(opt.adapter_repo, name, revision=opt.adapter_revision, local_dir=adapter, token=False)
        verify_adapter(adapter)

    args = evaluate.parse_args([
        "--data", str(data), "--split", "test", "--adapter", str(adapter or ""),
        "--device", "cuda:0", "--seed", str(opt.seed), "--output", str(opt.out),
        "--no-thinking", "--attn-implementation", "sdpa", "--dtype", "bfloat16",
        "--max-length", "2048", "--max-new-tokens", "64",
    ])
    if opt.arm == "pair":
        args.save_every = 16
        summary = evaluate.run(args)["metrics"]
    else:
        summary = single_arm(args, opt.arm, rows)
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
