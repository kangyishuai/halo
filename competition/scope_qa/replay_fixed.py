"""Evaluate the measured base or the fixed step-60 Qwen adapter."""

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
TEST_SHA = "b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc"
ADAPTER_SHA = {
    "adapter_config.json": "6bcc4653bf46c89c7b4afc36185379df7f57b43301755577a748e8f9895c6986",
    "adapter_model.safetensors": "0441a97282ec2cb8514a5c3850fc3929081d6902b0dae4713c5db4d66ef1c8ec",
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
    parser.add_argument("--plan", "--dry-run", action="store_true")
    args = parser.parse_args()
    remote = re.fullmatch(
        r"https://huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/tree/([0-9a-f]{40})",
        args.adapter,
    )
    adapter = Path(args.adapter).expanduser().resolve() if args.adapter and not remote else None
    if adapter is not None and not adapter.is_dir():
        parser.error("Use a local adapter directory or a Hugging Face model URL pinned to its full commit")
    if adapter is not None:
        for name, digest in ADAPTER_SHA.items():
            verify(adapter / name, digest)
    arm = "adapter" if args.adapter else "base"
    if args.plan:
        with TemporaryDirectory() as staging:
            data = Path(staging) / "test.jsonl"
            subprocess.run(
                [sys.executable, str(HERE / "load_data.py"), "--source", "r3_eval",
                 "--mode", "generate", "--output", str(data)],
                check=True, stdout=subprocess.DEVNULL,
            )
            verify(data, TEST_SHA)
        print(json.dumps({"arm": arm, "seed": args.seed, "test_sha256": TEST_SHA,
                          "local_adapter_verified": adapter is not None, "downloaded": False}))
        return
    if args.out is None or args.out.resolve().is_relative_to(ROOT):
        parser.error("Use a new output directory outside the checkout")
    output = args.out.resolve()
    output.mkdir(parents=True)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        os.environ.pop(key, None)
    if remote:
        from huggingface_hub import hf_hub_download

        repo, revision = remote.groups()
        adapter = output / "adapter-input"
        for name, digest in ADAPTER_SHA.items():
            path = hf_hub_download(repo, name, revision=revision, token=False, local_dir=adapter)
            verify(Path(path), digest)
    command = ["bash", str(HERE / "eval.sh"), "--data-mode", "generate", "--seed", str(args.seed),
               "--output-dir", str(output), "--batch-size", "8"]
    if adapter:
        command.extend(("--adapter", str(adapter)))
    subprocess.run(command, cwd=ROOT, env={**os.environ, "PYTHON_BIN": sys.executable, "FT_HF_DATA_DIR": str(output / "data")}, check=True)


if __name__ == "__main__":
    main()
