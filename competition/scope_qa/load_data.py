"""Resolve the pinned ft-gpt-oss data into an output file, anonymously, with a digest check.

The candidate ships no training or evaluation rows. A source is either downloaded from
the exact public Hugging Face revision declared in ``sources.json`` or rebuilt from the
pinned generator, and either path must reproduce the declared SHA-256. ``--fixture`` is
for local loader checks only: it verifies a small caller-supplied file and marks the run
as a fixture so its rows cannot be presented as an evaluation result.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES_PATH = HERE / "sources.json"
REVISION_PATTERN = re.compile(r"^[0-9a-f]{40}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
REPO_PATTERN = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
MAX_FIXTURE_ROWS = 8


class LoadError(Exception):
    """A source cannot be resolved as declared."""


def _anonymous_environment():
    # The loader is anonymous by construction: no token is read and implicit credentials are off.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ.pop("HF_TOKEN", None)
    os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)


_anonymous_environment()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_rows(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise LoadError(f"{path}:{number}: invalid JSON: {error}") from error
        if not isinstance(row, dict):
            raise LoadError(f"{path}:{number}: each row must be a JSON object")
        rows.append(row)
    return rows


def _pair_count(rows):
    groups = {}
    for row in rows:
        row_id = row.get("id")
        if not isinstance(row_id, str):
            raise LoadError("every row must have a string id")
        prefix, separator, index = row_id.rpartition("-")
        if not separator or not index.isdigit():
            raise LoadError(f"row id must end in '-<number>': {row_id!r}")
        groups.setdefault((prefix, int(index) // 2), []).append(row_id)
    incomplete = [key for key, ids in groups.items() if len(ids) != 2 or len(set(ids)) != 2]
    if incomplete:
        raise LoadError(f"{len(incomplete)} pair(s) do not have exactly two distinct rows")
    return len(groups)


def _verify(path, expected_sha256, expected_rows, expected_pairs=None):
    actual = _sha256(path)
    if actual != expected_sha256:
        raise LoadError(
            f"digest mismatch for {path}: expected {expected_sha256}, got {actual}. "
            "The source is not the pinned version."
        )
    rows = _read_rows(path)
    if len(rows) != expected_rows:
        raise LoadError(f"row count mismatch for {path}: expected {expected_rows}, got {len(rows)}")
    result = {"sha256": actual, "rows": len(rows)}
    if expected_pairs is not None:
        # Training rows drop their id when the assistant target is appended; the audit checks
        # their pair structure, while the loader can only verify the even split there.
        if all(isinstance(row.get("id"), str) for row in rows):
            pairs = _pair_count(rows)
        else:
            pairs = len(rows) // 2
        if pairs != expected_pairs:
            raise LoadError(f"pair count mismatch for {path}: expected {expected_pairs}, got {pairs}")
        result["pairs"] = pairs
    return result


def _load_sources():
    try:
        document = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise LoadError(f"cannot read {SOURCES_PATH}: {error}") from error
    sources = document.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise LoadError(f"{SOURCES_PATH} declares no sources")
    return sources


def _source_names():
    return sorted(_load_sources())


def _source_spec(name):
    sources = _load_sources()
    if name not in sources:
        raise LoadError(f"unknown source {name!r}; known sources: {', '.join(sorted(sources))}")
    spec = sources[name]
    for key in ("sha256", "generator", "generator_output", "generator_args", "rows"):
        if key not in spec:
            raise LoadError(f"source {name!r} lacks {key!r} in {SOURCES_PATH}")
    if not isinstance(spec["sha256"], str) or not SHA256_PATTERN.fullmatch(spec["sha256"]):
        raise LoadError(f"source {name!r} has an invalid sha256")
    if not isinstance(spec["rows"], int) or spec["rows"] < 1:
        raise LoadError(f"source {name!r} has an invalid row count")
    if "pairs" in spec and (
        not isinstance(spec["pairs"], int) or spec["pairs"] < 1 or spec["pairs"] * 2 != spec["rows"]
    ):
        raise LoadError(f"source {name!r} has an invalid pair count")
    if not isinstance(spec["generator_args"], list) or not all(
        isinstance(item, str) for item in spec["generator_args"]
    ):
        raise LoadError(f"source {name!r} has invalid generator arguments")
    if Path(spec["generator_output"]).name != spec["generator_output"]:
        raise LoadError(f"source {name!r} generator_output must be a file name, not a path")
    generator = (HERE / spec["generator"]).resolve()
    if HERE not in generator.parents:
        raise LoadError(f"source {name!r} generator escapes the candidate directory")
    if not generator.is_file():
        raise LoadError(f"source {name!r} generator does not exist: {generator}")
    return spec, generator


def _validate_public(source, spec):
    public = spec.get("public")
    if not public:
        raise LoadError(
            f"source {source!r} has no public Hugging Face address yet: {spec.get('public_status', 'unpublished')}"
        )
    if not isinstance(public, dict):
        raise LoadError(f"source {source!r} public entry must be an object or null")
    missing = [key for key in ("repo", "revision", "filename") if not public.get(key)]
    if missing:
        raise LoadError(f"source {source!r} public entry lacks {', '.join(missing)}")
    if not isinstance(public["repo"], str) or not REPO_PATTERN.fullmatch(public["repo"]):
        raise LoadError(f"source {source!r} public repo must be '<owner>/<name>'")
    if not isinstance(public["revision"], str) or not REVISION_PATTERN.fullmatch(public["revision"]):
        raise LoadError(
            f"source {source!r} public revision must be a 40-hex commit, not a branch or tag"
        )
    filename = public["filename"]
    if (
        not isinstance(filename, str)
        or filename.startswith("/")
        or "\\" in filename
        or ".." in Path(filename).parts
    ):
        raise LoadError(f"source {source!r} public filename must be a relative path inside the repo")
    if public.get("repo_type", "dataset") not in ("dataset", "model"):
        raise LoadError(f"source {source!r} public repo_type must be 'dataset' or 'model'")
    return public


def _download_public(public):
    _anonymous_environment()
    try:
        from huggingface_hub import hf_hub_download  # noqa: PLC0415
    except ImportError as error:
        raise LoadError(
            "huggingface_hub is not installed; use --mode generate or run inside the Halo image"
        ) from error
    try:
        return Path(
            hf_hub_download(
                repo_id=public["repo"],
                filename=public["filename"],
                revision=public["revision"],
                repo_type=public.get("repo_type", "dataset"),
                token=False,
            )
        )
    except Exception as error:  # huggingface_hub raises several types; keep the cause visible
        raise LoadError(
            f"anonymous download failed for {public['repo']}@{public['revision']}: {error}"
        ) from error


def _generate(source, spec, generator):
    with tempfile.TemporaryDirectory(prefix=f"ft-gpt-oss-{source}-") as temporary:
        output_dir = Path(temporary)
        command = [sys.executable, str(generator), str(output_dir), *spec["generator_args"]]
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode != 0:
            detail = completed.stderr.strip() or completed.stdout.strip() or "no output"
            raise LoadError(f"generator for {source!r} failed: {detail}")
        generated = output_dir / spec["generator_output"]
        if not generated.is_file():
            raise LoadError(f"generator for {source!r} did not write {spec['generator_output']}")
        with tempfile.NamedTemporaryFile(
            prefix=f"{source}-", suffix=".jsonl", dir=tempfile.gettempdir(), delete=False
        ) as handle:
            staged = Path(handle.name)
        try:
            shutil.copyfile(generated, staged)
            return staged
        except Exception:
            staged.unlink(missing_ok=True)
            raise


def _copy_atomic(source_path, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{output.name}.", suffix=".tmp", dir=str(output.parent), delete=False
    ) as handle:
        staged = Path(handle.name)
    try:
        shutil.copyfile(source_path, staged)
        os.replace(staged, output)
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def _planned(source, spec, generator, mode):
    if mode == "public":
        public = _validate_public(source, spec)
        return {
            "source": source,
            "mode": "public",
            "repo": public["repo"],
            "revision": public["revision"],
            "filename": public["filename"],
            "expected_sha256": spec["sha256"],
            "expected_rows": spec["rows"],
            "expected_pairs": spec.get("pairs"),
        }
    return {
        "source": source,
        "mode": "generate",
        "generator": str(generator.relative_to(HERE)),
        "generator_args": spec["generator_args"],
        "expected_sha256": spec["sha256"],
        "expected_rows": spec["rows"],
        "expected_pairs": spec.get("pairs"),
    }


def main():
    try:
        source_names = _source_names()
    except LoadError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=source_names)
    parser.add_argument("--fixture", type=Path, help="local fixture for loader tests only")
    parser.add_argument("--sha256", help="required with --fixture; must match the fixture bytes")
    parser.add_argument("--rows", type=int, help="optional expected row count for --fixture")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=["auto", "public", "generate"], default="auto")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if bool(args.source) == bool(args.fixture):
        parser.error("pass exactly one of --source or --fixture")
    if args.fixture and not args.sha256:
        parser.error("--fixture requires --sha256")
    if args.fixture and (args.rows is None or args.rows > MAX_FIXTURE_ROWS):
        parser.error(f"--fixture requires --rows between 1 and {MAX_FIXTURE_ROWS}; it is a small local test")
    if args.fixture and args.mode != "auto":
        parser.error("--mode does not apply to --fixture")
    if args.sha256 and not SHA256_PATTERN.fullmatch(args.sha256):
        parser.error("--sha256 must be 64 lowercase hex characters")
    if args.rows is not None and args.rows < 1:
        parser.error("--rows must be positive")

    try:
        if args.fixture:
            if not args.fixture.is_file():
                raise LoadError(f"fixture does not exist: {args.fixture}")
            if args.dry_run:
                checked = _verify(args.fixture, args.sha256, args.rows)
                print(
                    json.dumps(
                        {"source": "fixture", "mode": "fixture", "fixture": True, "dry_run": True, **checked}
                    )
                )
                return
            checked = _verify(args.fixture, args.sha256, args.rows)
            _copy_atomic(args.fixture, args.output)
            print(
                json.dumps(
                    {
                        "source": "fixture",
                        "mode": "fixture",
                        "fixture": True,
                        "scoring_allowed": False,
                        "path": str(args.output),
                        "warning": "fixture rows are not evaluation data; do not report scores",
                        **checked,
                    }
                )
            )
            return

        spec, generator = _source_spec(args.source)
        if args.sha256 and args.sha256 != spec["sha256"]:
            raise LoadError(
                f"--sha256 does not match the pinned source: expected {spec['sha256']}, got {args.sha256}"
            )
        mode = args.mode
        if mode == "auto":
            mode = "public" if spec.get("public") else "generate"
        plan = _planned(args.source, spec, generator, mode)
        if args.dry_run:
            print(json.dumps({**plan, "fixture": False, "dry_run": True}))
            return

        staged = None
        if mode == "public":
            public = _validate_public(args.source, spec)
            staged = _download_public(public)
        else:
            staged = _generate(args.source, spec, generator)
        try:
            checked = _verify(staged, spec["sha256"], spec["rows"], expected_pairs=spec.get("pairs"))
            _copy_atomic(staged, args.output)
        finally:
            if staged is not None and staged.exists():
                staged.unlink()
        print(
            json.dumps(
                {
                    "source": args.source,
                    "mode": mode,
                    "fixture": False,
                    "scoring_allowed": True,
                    "path": str(args.output),
                    **checked,
                }
            )
        )
    except LoadError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
