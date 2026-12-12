"""Replay evidence checks on the pinned Inkling base and the released adapter."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
EVAL_FILES = ("prompts.json", "gold.json")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")


def get_files(reference, kind, files, destination):
    folder = Path(reference)
    if folder.is_dir():
        for name in files:
            shutil.copyfile(folder / name, destination / name)
        return
    from huggingface_hub import hf_hub_download

    repo, delimiter, revision = reference.partition("@")
    if not delimiter or len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"Use a local directory or a pinned {kind} repo in the form owner/repo@<commit>.")
    for name in files:
        downloaded = hf_hub_download(repo, name, repo_type=kind, revision=revision, token=False)
        shutil.copyfile(downloaded, destination / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval", required=True, help="Evaluation directory or pinned Hugging Face dataset repo")
    parser.add_argument("--adapter", required=True, help="Adapter directory or pinned Hugging Face model repo")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify-inputs-only", action="store_true", help="Check files and hashes without loading the model")
    parser.add_argument("--arm", choices=("base", "candidate"), help="Default: evaluate both arms.")
    parser.add_argument("--seed", type=int, help="Default: evaluate all locked seeds.")
    args = parser.parse_args()
    locked = json.loads((HERE / "eval-lock.json").read_bytes())
    if args.seed is not None and args.seed not in locked["eval_seeds"]:
        parser.error("Choose a seed from eval-lock.json")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    adapter = output / "adapter-75"
    adapter.mkdir()
    get_files(args.eval, "dataset", EVAL_FILES, output)
    get_files(args.adapter, "model", ADAPTER_FILES, adapter)
    for path in ("eval-lock.json", "probe.py", "score.py", "general-controls.json"):
        shutil.copyfile(HERE / path, output / path)
    shutil.copytree(HERE.parent / "tool_tables", output / "tool_tables", ignore=shutil.ignore_patterns("__pycache__"))
    locked = json.loads((output / "eval-lock.json").read_bytes())
    hashes = {
        "prompts.json": locked["prompts_sha256"],
        "gold.json": locked["gold_sha256"],
        "general-controls.json": locked["general_controls_sha256"],
        **{f"adapter-75/{name}": digest for name, digest in locked["adapter_sha256"].items()},
    }
    for name, expected in hashes.items():
        if sha256((output / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from the preregistered H200 input.")
    if args.verify_inputs_only:
        print(f"Verified {len(hashes)} pinned input files.")
        return
    env = {**os.environ, "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    for var in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACEHUB_API_TOKEN"):
        env.pop(var, None)
    selection = ["--arm", args.arm] if args.arm else []
    seeds = [args.seed] if args.seed is not None else locked["eval_seeds"]
    decode = [sys.executable, str(output / "probe.py"), *selection]
    if args.seed is not None:
        decode.extend(["--seed", str(args.seed)])
    subprocess.run(decode, cwd=output, env=env, check=True)
    for seed in seeds:
        scoring = output / f"seed-{seed}"
        scoring.mkdir()
        for name in ("prompts.json", "gold.json", "eval-lock.json", "score.py"):
            shutil.copyfile(output / name, scoring / name)
        shutil.copyfile(output / f"results-{seed}.jsonl", scoring / "results.jsonl")
        score = [sys.executable, str(scoring / "score.py"), *selection, "--seed", str(seed)]
        subprocess.run(score, cwd=scoring, env=env, check=True)


if __name__ == "__main__":
    main()
