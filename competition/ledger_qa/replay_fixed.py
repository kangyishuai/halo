"""Evaluate the measured base or the fixed step-60 Gemma adapter."""

import argparse
import json
import os
import re
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TEST_SHA = "a4ff235885d6e6dc01bb879fec69f1cc374a2052a61bf4a06131103c24ed8783"
ADAPTER_SHA = {
    "adapter_config.json": "1f2f925a2e61ec93f79be174e81ba9b43f3748adaf82a97360c6a1a010396ff9",
    "adapter_model.safetensors": "9832849f4cc48c35d70823a4f514ce41b5f92dc785dcfafa01e69b6a4d281706",
}


def verify(path, expected):
    with path.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    parser.add_argument("--adapter", default="", help="Local directory or a pinned public Hugging Face model URL")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    with TemporaryDirectory() as scratch:
        subprocess.run(["bash", str(HERE / "bootstrap_data.sh"), scratch],
                       env={**os.environ, "PYTHON_BIN": sys.executable}, stdout=sys.stderr, check=True)
        replay(args, Path(scratch) / "test.jsonl", parser)


def replay(args, data, parser):
    remote = re.fullmatch(
        r"https://huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/tree/([0-9a-f]{40})",
        args.adapter,
    )
    adapter = Path(args.adapter).expanduser().resolve() if args.adapter and not remote else None
    if adapter is not None and not adapter.is_dir():
        parser.error("Use a local adapter directory or a Hugging Face model URL pinned to its full commit")
    verify(data, TEST_SHA)
    if adapter is not None:
        for name, digest in ADAPTER_SHA.items():
            verify(adapter / name, digest)
    arm = "adapter" if args.adapter else "base"
    if args.plan:
        summary = {"arm": arm, "seed": args.seed, "test_sha256": TEST_SHA,
                   "local_adapter_verified": adapter is not None, "downloaded": False}
        sys.stdout.write(json.dumps(summary) + "\n")
        return
    if args.out is None or args.out.resolve().is_relative_to(ROOT):
        parser.error("Use a new output directory outside the checkout")
    output = args.out.resolve()
    output.mkdir(parents=True)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        os.environ.pop(key, None)
    if remote:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415 - offline plans need no Hub client

        repo, revision = remote.groups()
        adapter = output / "adapter-input"
        for name, digest in ADAPTER_SHA.items():
            path = hf_hub_download(repo, name, revision=revision, token=False, local_dir=adapter)
            verify(Path(path), digest)
    command = ["bash", str(HERE / "eval.sh"), "--dataset", str(data), "--arm", arm, "--seed", str(args.seed),
               "--output-dir", str(output), "--batch-size", "8", "--max-new-tokens", "64"]
    if adapter:
        command.extend(("--adapter", str(adapter)))
    subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHON_BIN": sys.executable}, check=True)


if __name__ == "__main__":
    main()
