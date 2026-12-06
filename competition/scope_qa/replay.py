"""Replay one GPT-OSS evaluation arm with fixed input, adapter and generation settings."""

import argparse
import json
import os
import re
import subprocess
import sys
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory

from huggingface_hub import hf_hub_download

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEST_SHA = "b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc"
TEMPLATE_SHA = "adb1f88bd9f1233dac007ac5d5ebbbbb3942bac1abb641df6e98c49400c16bfb"
ADAPTER_SHA = {
    "adapter_config.json": "67428df7d977174e1c1f7be1b8559ecd8f4dd97149a96ed231d2fefe24c24064",
    "adapter_model.safetensors": "cf9af4fe7294a6f574d07b66a0c60b9a83b3b30f915c6de842fb6f4b7b289515",
}


def verify(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def create_test(path):
    subprocess.run(
        [sys.executable, str(HERE / "load_data.py"), "--source=gptoss_test", "--mode=generate", f"--output={path}"],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    verify(path, TEST_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=("base", "adapter"))
    parser.add_argument("--seed", choices=(0, 1, 2), default=0, type=int)
    parser.add_argument("--adapter-dir", type=Path)
    parser.add_argument("--adapter-repo")
    parser.add_argument("--adapter-revision")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    remote = args.adapter_repo is not None or args.adapter_revision is not None
    if args.arm == "base" and (remote or args.adapter_dir):
        parser.error("The base arm takes no adapter")
    if args.arm == "adapter" and bool(args.adapter_dir) == remote:
        parser.error("Give a local adapter or a pinned public adapter")
    if remote and (
        not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.adapter_repo or "")
        or not re.fullmatch(r"[0-9a-f]{40}", args.adapter_revision or "")
    ):
        parser.error("A public adapter needs owner/name and a full revision SHA")
    if not args.plan and (args.out is None or args.out.resolve().is_relative_to(ROOT)):
        parser.error("Give a new output directory outside the checkout")

    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        os.environ.pop(key, None)
    verify(HERE / "gpt-oss-harmony-2030-01-01.jinja", TEMPLATE_SHA)
    adapter = args.adapter_dir.resolve() if args.adapter_dir else None
    if adapter:
        for name, digest in ADAPTER_SHA.items():
            verify(adapter / name, digest)
    if args.plan:
        with TemporaryDirectory() as scratch:
            create_test(Path(scratch) / "test.jsonl")
        sys.stdout.write(
            json.dumps(
                {
                    "arm": args.arm,
                    "seed": args.seed,
                    "rows": 192,
                    "test_sha256": TEST_SHA,
                    "local_adapter_verified": adapter is not None,
                    "downloaded": False,
                }
            )
            + "\n"
        )
        return

    out = args.out.resolve()
    out.mkdir()
    fixture = out / "test.jsonl"
    create_test(fixture)
    if remote:
        adapter = out / "adapter"
        for name, digest in ADAPTER_SHA.items():
            hf_hub_download(args.adapter_repo, name, revision=args.adapter_revision, token=False, local_dir=adapter)
            verify(adapter / name, digest)
    command = [
        "bash",
        str(HERE / "eval.sh"),
        "--dataset",
        str(fixture),
        "--seed",
        str(args.seed),
        "--output-dir",
        str(out),
    ]
    if adapter:
        command.extend(("--adapter", str(adapter)))
    subprocess.run(command, check=True, env={**os.environ, "PYTHON_BIN": sys.executable})


if __name__ == "__main__":
    main()
