"""Run the original training recipe or evaluate one model with one of the reported seeds."""

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("42", "43", "44")
MODEL_REPO = "kang0110/halo-ft-glimmer-archive"
MODEL_REVISION = "6e78c51039b0e6657197bec9d6752a21c4cf68ef"
DIGESTS = {
    "adapter_config.json": "13a23aaba5f9c7f1652dcfb8a4d59e157f8826892db00eb9e13851fabbdbdd96",
    "adapter_model.safetensors": "36319de8d0710377eedc3720bba6c37d361a2b6ade504e393b85dd849d6eccb0",
}


def destination():
    requested = os.environ.get("OUT")
    if requested:
        path = Path(requested)
        if not path.is_absolute() or path.is_symlink() or ".." in path.parts:
            raise ValueError("Set OUT to a new absolute path outside the checkout")
        path = path.resolve()
    else:
        path = Path(tempfile.gettempdir()).resolve()
    if path.is_relative_to(ROOT):
        raise ValueError("Use a scratch directory outside the checkout")
    if requested:
        path.mkdir(mode=0o700, parents=True, exist_ok=False)
        return path
    return Path(tempfile.mkdtemp(prefix="halo-ft-meta-", dir=path))


def published_adapter(work):
    supplied = os.environ.get("ADAPTER")
    if supplied:
        path = Path(supplied)
        if not path.is_absolute() or not path.is_dir():
            raise ValueError("ADAPTER must be an absolute directory with the published files")
    else:
        from huggingface_hub import hf_hub_download

        path = work / "published"
        for name in DIGESTS:
            hf_hub_download(MODEL_REPO, name, revision=MODEL_REVISION, token=False, local_dir=path)
    for filename, expected in DIGESTS.items():
        with (path / filename).open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Unexpected adapter file: {filename}")
    return str(path.resolve())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "eval"))
    args = parser.parse_args()
    if not __debug__:
        parser.error("Enable Python checks")
    if args.mode == "eval":
        arm = os.environ.get("ARM", "base")
        seed = os.environ.get("SEED", SEEDS[0])
        if arm not in ("base", "adapter") or seed not in SEEDS:
            parser.error(f"Set ARM to base or adapter and SEED to one of {SEEDS}")
        if arm == "base" and os.environ.get("ADAPTER"):
            parser.error("Unset ADAPTER when evaluating the base")
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        os.environ.pop(name, None)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_TELEMETRY="1")
    env = os.environ.copy()
    for name in ("ADAPTER", "ADAPTER_REPO", "ADAPTER_REVISION", "OUT", "OUTPUT_DIR",
                 "FT_MISTRAL_DATA", "GLIMMER_DATA_DIR", "FT_HF_DATA_DIR", "SEED", "ARM"):
        env.pop(name, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHON_BIN=sys.executable, PYTHON=sys.executable)
    work = destination()
    out = str(work / "run")
    print(f"Output: {work}", flush=True)
    if args.mode == "train":
        env["OUT"] = out
        command = ["bash", "competition/glimmer_archive/run_pipeline.sh", "--train-only"]
    else:
        print(f"Evaluating {arm} with seed {seed}", flush=True)
        command = ["bash", "competition/glimmer_archive/eval_entry.sh", "--output", str(work / "model.jsonl"),
                   "--seed", seed]
        if arm == "adapter":
            command.extend(["--adapter", published_adapter(work)])
    subprocess.run(command, check=True, cwd=ROOT, env=env)


if __name__ == "__main__":
    main()
