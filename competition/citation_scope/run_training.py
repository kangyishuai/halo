"""Reproduce the original Halo SFT run and prepare the 75% inference adapter."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import yaml

from rebuild_training import TRAIN_SHA

COMMIT = "e4048dd7cbbfbc71dacf58281fa0f9063675af9f"
UPSTREAM = "https://github.com/whitecircle/halo.git"
HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", required=True, help="Local train.jsonl or pinned Hugging Face dataset repo")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = Path(args.train)
    if not data.is_file():
        from huggingface_hub import hf_hub_download

        repo, sep, revision = args.train.partition("@")
        if not sep or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
            raise ValueError("Use a local training file or owner/dataset@<commit>.")
        data = Path(hf_hub_download(repo, "train.jsonl", repo_type="dataset", revision=revision, token=False))
    data = data.resolve()
    if sha256(data.read_bytes()).hexdigest() != TRAIN_SHA:
        raise ValueError("The supplied training file differs from the original Halo inputs.")
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=False)
    env = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        env.pop(key, None)
    with TemporaryDirectory(prefix="halo-inkling-training-") as workspace:
        checkout = Path(workspace) / "checkout"
        subprocess.run(["git", "init", "-q", str(checkout)], check=True)
        subprocess.run(["git", "fetch", "--depth=1", "--no-tags", UPSTREAM, COMMIT], cwd=checkout, check=True)
        subprocess.run(["git", "checkout", "-q", "--detach", COMMIT], cwd=checkout, check=True)
        recipe = yaml.safe_load((HERE / "recipe.yaml").read_bytes())
        recipe.update(dataset=str(data), output_dir=str(destination / "checkpoints"))
        live_recipe = destination / "runtime-recipe.yaml"
        live_recipe.write_text(yaml.safe_dump(recipe, sort_keys=False))
        env["PYTHONPATH"] = str(checkout)
        subprocess.run(
            [sys.executable, "-B", "scripts/training/sft.py", str(live_recipe)],
            cwd=checkout, env=env, check=True,
        )

    original = destination / "checkpoints" / "checkpoint-48"
    output = destination / "adapter-75"
    output.mkdir()
    config = json.loads((original / "adapter_config.json").read_bytes())
    assert config["lora_alpha"] == 32 and not config.get("alpha_pattern") and not config.get("use_rslora")
    config["lora_alpha"] = 24
    shutil.copyfile(original / "adapter_model.safetensors", output / "adapter_model.safetensors")
    (output / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(f"Created inference adapter: {output}")


if __name__ == "__main__":
    main()
