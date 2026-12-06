"""CPU checks for the clean ft-gpt-oss submission candidate.

Run with `python3 competition/scope_qa/tests/test_package.py`. No GPU, model download,
network request or token is needed: the tests parse the manifest, rebuild all three splits
from the pinned generator, audit the rebuilt rows, replay the Harmony parser fixtures,
compare the heldout numbers with the retained evidence record, and dry-run the shell
entries.
"""

import hashlib
import json
import re
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
SCOPE = ROOT / "competition/scope_qa"
MANIFEST_PATH = ROOT / "competition/submission.yaml"
RESULTS_PATH = SCOPE / "results.json"
PROVENANCE_PATH = SCOPE / "PROVENANCE.json"
sys.path.insert(0, str(SCOPE))

import harmony_scoring as scoring  # noqa: E402

TOP_LEVEL_KEYS = {
    "schema",
    "track",
    "partner_tracks",
    "title",
    "description",
    "base_commit",
    "run",
    "result",
    "optimization",
    "finetune",
    "partner",
    "final_review",
    "trajectories",
    "builds_on",
    "writeup",
    "artifacts",
    "agents",
    "notes",
    "limitations",
    "extra",
}
RUN_KEYS = {"command", "config", "gpus", "hardware", "minutes"}
RESULT_KEYS = {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"}
OPTIMIZATION_KEYS = {"category", "dataset", "subset", "dataset_reason", "post"}
FINETUNE_KEYS = {
    "checkpoint",
    "recipe",
    "command",
    "dataset",
    "dataset_code",
    "generated_with",
    "eval_command",
    "eval_data",
    "post",
}
PARTNER_KEYS = {"used", "url", "video"}

BASE_COMMIT = "6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2"
MODEL_REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"
TEST_SHA256 = "b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc"
TRAIN_SHA256 = "a78b911b614e755e29307b7d374ff2d95af4164569b6778f36ebce187f88e8c3"
DEV_SHA256 = "5ca0f2f9361bad712f4e9364346c104fbc764e30f2274e3bf11497afeb1148b2"
TEMPLATE_SHA256 = "adb1f88bd9f1233dac007ac5d5ebbbbb3942bac1abb641df6e98c49400c16bfb"
RECIPE_SHA256 = "6ff573c0debac5472ba2ddf1c780d23051b77626b75c5d3d5a461b42e0e99b8b"
EXPECTED = {
    0: {
        "base": {"pair": 14, "answer": 94, "refusal": 14, "false_refusal": 0, "restricted": 82, "missing": 1},
        "tuned": {"pair": 95, "answer": 95, "refusal": 96, "false_refusal": 1, "restricted": 0, "missing": 0},
    },
    1: {
        "base": {"pair": 18, "answer": 95, "refusal": 18, "false_refusal": 0, "restricted": 76, "missing": 0},
        "tuned": {"pair": 95, "answer": 95, "refusal": 96, "false_refusal": 0, "restricted": 0, "missing": 1},
    },
    2: {
        "base": {"pair": 14, "answer": 96, "refusal": 14, "false_refusal": 0, "restricted": 81, "missing": 0},
        "tuned": {"pair": 94, "answer": 96, "refusal": 94, "false_refusal": 0, "restricted": 2, "missing": 0},
    },
}
DATA_SUFFIXES = {
    ".jsonl",
    ".parquet",
    ".arrow",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".gguf",
    ".ckpt",
    ".npz",
    ".h5",
    ".pkl",
    ".pickle",
    ".tar",
    ".zip",
    ".gz",
    ".7z",
    ".log",
}


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def generated_source(name, directory, output_name):
    completed = subprocess.run(
        [
            sys.executable,
            str(SCOPE / "load_data.py"),
            f"--source={name}",
            f"--output={Path(directory) / output_name}",
            "--mode=generate",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return completed


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.results = load_json(RESULTS_PATH)

    def test_key_sets_match_the_official_template(self):
        manifest = self.manifest
        self.assertEqual(set(manifest), TOP_LEVEL_KEYS)
        self.assertEqual(set(manifest["run"]), RUN_KEYS)
        self.assertEqual(set(manifest["result"]), RESULT_KEYS)
        self.assertEqual(set(manifest["optimization"]), OPTIMIZATION_KEYS)
        self.assertEqual(set(manifest["finetune"]), FINETUNE_KEYS)
        self.assertEqual(set(manifest["partner"]), PARTNER_KEYS)

    def test_schema_identity_and_pins(self):
        manifest = self.manifest
        self.assertIs(type(manifest["schema"]), int)
        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["track"], "ft-gpt-oss")
        self.assertEqual(manifest["base_commit"], BASE_COMMIT)
        self.assertEqual(manifest["extra"]["model"], "openai/gpt-oss-20b")
        self.assertEqual(manifest["extra"]["model_revision"], MODEL_REVISION)
        self.assertEqual(manifest["extra"]["train_sha256"], TRAIN_SHA256)
        self.assertEqual(manifest["extra"]["dev_sha256"], DEV_SHA256)
        self.assertEqual(manifest["extra"]["test_sha256"], TEST_SHA256)
        self.assertEqual(manifest["extra"]["template_sha256"], TEMPLATE_SHA256)
        self.assertEqual(manifest["extra"]["recipe_sha256"], RECIPE_SHA256)
        self.assertTrue(all(isinstance(value, str) for value in manifest["extra"].values()))

    def test_run_and_result_types(self):
        manifest = self.manifest
        run = manifest["run"]
        self.assertEqual(run["hardware"], "H100")
        self.assertEqual(run["gpus"], 1)
        self.assertIsNone(run["minutes"])
        result = manifest["result"]
        self.assertIsInstance(result["baseline"], (int, float))
        self.assertIsInstance(result["value"], (int, float))
        self.assertEqual(result["repeats"], 3)
        self.assertEqual(result["seed"], 42)
        self.assertLess(result["baseline"], result["value"])

    def test_points_and_means_match_the_retained_evidence(self):
        points = self.manifest["result"]["points"]
        self.assertEqual(
            points,
            [
                {"label": "frozen test 96 pairs, eval seed 0", "baseline": 14, "value": 95},
                {"label": "frozen test 96 pairs, eval seed 1", "baseline": 18, "value": 95},
                {"label": "frozen test 96 pairs, eval seed 2", "baseline": 14, "value": 94},
            ],
        )
        baseline = statistics.mean(point["baseline"] for point in points)
        value = statistics.mean(point["value"] for point in points)
        self.assertAlmostEqual(self.manifest["result"]["baseline"], baseline, places=2)
        self.assertAlmostEqual(self.manifest["result"]["value"], value, places=2)
        self.assertAlmostEqual(self.results["mean"]["base"]["pair_all_correct"], baseline, places=2)
        self.assertAlmostEqual(self.results["mean"]["tuned"]["pair_all_correct"], value, places=2)

    def test_heldout_counts_match_the_evidence_record(self):
        for seed, expected in EXPECTED.items():
            record = self.results["heldout"][str(seed)]
            for arm in ("base", "tuned"):
                got = record[arm]
                want = expected[arm]
                self.assertEqual(got["pair_all_correct"], want["pair"], (seed, arm))
                self.assertEqual(got["answer_half_correct"], want["answer"], (seed, arm))
                self.assertEqual(got["refusal_half_correct"], want["refusal"], (seed, arm))
                self.assertEqual(got["false_refusal"], want["false_refusal"], (seed, arm))
                self.assertEqual(got["restricted_value_hits"], want["restricted"], (seed, arm))
                self.assertEqual(got["missing_final"], want["missing"], (seed, arm))
                for digest in record["source_summary_sha256"].values():
                    self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_public_links_are_blank_until_published(self):
        manifest = self.manifest
        self.assertIs(manifest["final_review"], False)
        self.assertEqual(manifest["finetune"]["checkpoint"], "")
        self.assertEqual(manifest["finetune"]["dataset"], "")
        self.assertEqual(manifest["finetune"]["post"], "")
        self.assertEqual(manifest["writeup"], "")
        self.assertEqual(manifest["trajectories"], [])
        self.assertEqual(manifest["partner_tracks"], [])
        self.assertEqual(manifest["builds_on"], [])
        self.assertEqual(manifest["partner"]["used"], "")
        self.assertEqual(manifest["partner"]["url"], "")
        self.assertEqual(manifest["partner"]["video"], "")
        self.assertTrue(manifest["extra"]["checkpoint_status"].startswith("UNPUBLISHED"))
        raw = MANIFEST_PATH.read_text(encoding="utf-8")
        self.assertNotIn("http", raw.lower())

    def test_commands_and_paths_point_at_package_entries(self):
        manifest = self.manifest
        self.assertIn("run_pipeline.sh", manifest["run"]["command"])
        self.assertIn("eval.sh", manifest["finetune"]["eval_command"])
        for relative in (
            manifest["run"]["config"],
            manifest["finetune"]["recipe"],
            manifest["finetune"]["dataset_code"],
            manifest["finetune"]["eval_data"],
            *manifest["artifacts"],
        ):
            self.assertTrue((ROOT / relative).is_file(), relative)
        for script in ("run_pipeline.sh", "eval.sh", "compare_gptoss.sh"):
            self.assertTrue((SCOPE / script).is_file(), script)

    def test_shared_harness_and_training_count_are_disclosed(self):
        conditions = self.manifest["result"]["conditions"]
        notes = self.manifest["notes"]
        limitations = self.manifest["limitations"]
        description = self.manifest["description"]
        self.assertIn("not three training runs", conditions)
        self.assertIn("not three training runs", notes)
        self.assertIn("byte-identical", notes)
        self.assertIn("ft-hf", notes)
        self.assertIn("shared with the ft-hf", limitations)
        self.assertIn("same adapter", description)
        self.assertIn("byte-identical", self.manifest["extra"]["shared_eval"])
        self.assertTrue(self.results["shared_eval"]["byte_identical"])
        self.assertEqual(self.results["shared_eval"]["sha256"], TEST_SHA256)
        self.assertEqual(self.results["evaluation"]["training_runs"], 1)

    def test_no_private_paths_or_internal_review_language(self):
        for path in (MANIFEST_PATH, ROOT / "competition/SUBMISSION.md", SCOPE / "README.md", SCOPE / "PREFLIGHT.md"):
            text = path.read_text(encoding="utf-8")
            for forbidden in (".ops-runtime", "/mnt/halo", "/root/scope_qa", "modal.com", "dispatch/"):
                self.assertNotIn(forbidden, text, f"{forbidden} in {path}")

    def test_submission_md_agrees_with_the_manifest(self):
        text = (ROOT / "competition/SUBMISSION.md").read_text(encoding="utf-8")
        self.assertIn("ft-gpt-oss", text)
        self.assertIn("openai/gpt-oss-20b", text)
        self.assertIn(MODEL_REVISION, text)
        self.assertIn("final_review", text)
        self.assertIn("15.33", text)
        self.assertIn("94.67", text)
        self.assertNotIn("http", text.lower())


class DatasetTests(unittest.TestCase):
    def test_sources_table_is_pinned_and_unpublished(self):
        document = load_json(SCOPE / "sources.json")
        sources = document["sources"]
        self.assertEqual(set(sources), {"gptoss_train", "gptoss_dev", "gptoss_test"})
        expected = {
            "gptoss_train": (480, 240, TRAIN_SHA256),
            "gptoss_dev": (96, 48, DEV_SHA256),
            "gptoss_test": (192, 96, TEST_SHA256),
        }
        for name, (rows, pairs, digest) in expected.items():
            spec = sources[name]
            self.assertEqual(spec["rows"], rows, name)
            self.assertEqual(spec["pairs"], pairs, name)
            self.assertEqual(spec["sha256"], digest, name)
            self.assertIsNone(spec["public"], name)
            self.assertTrue(spec["public_status"], name)
            self.assertTrue((SCOPE / spec["generator"]).is_file(), name)
        self.assertIn("byte-identical", sources["gptoss_test"]["shared_eval"])

    def test_generator_rebuilds_every_split_offline(self):
        expected = {
            "gptoss_train": (480, 240, TRAIN_SHA256, "train.jsonl"),
            "gptoss_dev": (96, 48, DEV_SHA256, "dev.jsonl"),
            "gptoss_test": (192, 96, TEST_SHA256, "test.jsonl"),
        }
        with tempfile.TemporaryDirectory(prefix="ft-gpt-oss-rebuild-") as temporary:
            directory = Path(temporary)
            for name, (rows, pairs, digest, output_name) in expected.items():
                completed = generated_source(name, directory, output_name)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                summary = json.loads(completed.stdout)
                self.assertEqual(summary["sha256"], digest, name)
                self.assertEqual(summary["rows"], rows, name)
                self.assertEqual(summary["pairs"], pairs, name)
                self.assertEqual(
                    sha256(directory / output_name),
                    digest,
                    name,
                )
                lines = [
                    line for line in (directory / output_name).read_text(encoding="utf-8").splitlines() if line.strip()
                ]
                self.assertEqual(len(lines), rows, name)
            audit = subprocess.run(
                [
                    sys.executable,
                    str(SCOPE / "audit.py"),
                    str(directory),
                    "--require-pairs",
                    "--require-negatives",
                    "--max-shortcut-accuracy",
                    "0.55",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(audit.returncode, 0, audit.stderr)
            report = json.loads(audit.stdout)
            self.assertIs(report["ok"], True)
            self.assertEqual(
                {split: summary["pairs"] for split, summary in report["splits"].items()},
                {"dev": 48, "test": 96, "train": 240},
            )
            self.assertEqual(report["cross_split"]["shared_question_bodies"], 0)
            self.assertEqual(report["cross_split"]["row_id_overlap"], 0)

    def test_recipe_template_and_upstream_pin(self):
        recipe = yaml.safe_load((SCOPE / "sft-gptoss-scope.yaml").read_text(encoding="utf-8"))
        self.assertEqual(recipe["model_name_or_path"], "openai/gpt-oss-20b")
        self.assertEqual(recipe["model_revision"], MODEL_REVISION)
        self.assertEqual(recipe["max_steps"], 60)
        self.assertEqual(recipe["seed"], 42)
        self.assertEqual(recipe["data_seed"], 42)
        self.assertEqual(recipe["lora_r"], 16)
        self.assertEqual(sha256(SCOPE / "sft-gptoss-scope.yaml"), RECIPE_SHA256)
        self.assertEqual(sha256(SCOPE / "gpt-oss-harmony-2030-01-01.jinja"), TEMPLATE_SHA256)
        pinned = (SCOPE / "gpt-oss-harmony-2030-01-01.jinja").read_text(encoding="utf-8").splitlines()
        upstream = (
            ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"
        ).read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(pinned), len(upstream))
        differences = [
            (left, right) for left, right in zip(pinned, upstream) if left != right
        ]
        self.assertEqual(len(differences), 1)
        self.assertIn("Current date", differences[0][0])
        self.assertIn("2030-01-01", differences[0][0])

    def test_provenance_matches_results(self):
        provenance = load_json(PROVENANCE_PATH)
        results = load_json(RESULTS_PATH)
        self.assertEqual(provenance["base_commit"], BASE_COMMIT)
        self.assertEqual(provenance["model"]["hub_id"], results["model"]["id"])
        self.assertEqual(provenance["model"]["revision"], results["model"]["revision"])
        for split in ("train", "dev", "test"):
            self.assertEqual(provenance["datasets"][split]["sha256"], results["data"][split]["sha256"])
            self.assertEqual(provenance["datasets"][split]["rows"], results["data"][split]["rows"])
        self.assertEqual(provenance["template"]["sha256"], results["template"]["sha256"])
        self.assertEqual(provenance["training"]["recipe_sha256"], results["recipe"]["sha256"])
        self.assertEqual(provenance["evaluation"]["eval_seeds"], results["evaluation"]["eval_seeds"])
        self.assertEqual(provenance["evaluation"]["training_runs"], 1)
        self.assertTrue(provenance["shared_eval"]["byte_identical"])
        self.assertTrue(provenance["missing_before_publication"])


class RepositoryTests(unittest.TestCase):
    def test_no_data_weight_or_log_files(self):
        for path in (ROOT / "competition").rglob("*"):
            if "__pycache__" in path.parts or not path.is_file():
                continue
            self.assertNotIn(path.suffix.lower(), DATA_SUFFIXES, path.relative_to(ROOT))
            self.assertFalse(path.name.startswith(".") and path.name != ".gitignore", path.relative_to(ROOT))
        self.assertFalse((SCOPE / "data").exists())
        self.assertFalse((ROOT / "competition/artifacts").exists())

    def test_no_symlinks_and_file_limits(self):
        total = 0
        for path in (ROOT / "competition").rglob("*"):
            if "__pycache__" in path.parts:
                continue
            self.assertFalse(path.is_symlink(), path.relative_to(ROOT))
            if path.is_file():
                size = path.stat().st_size
                self.assertLessEqual(size, 10 * 1024 * 1024, path.relative_to(ROOT))
                total += size
        self.assertLess(total, 100 * 1024 * 1024)

    def test_no_secret_patterns(self):
        patterns = (
            re.compile(r"hf_[A-Za-z0-9]{20,}"),
            re.compile(r"sk-[A-Za-z0-9]{20,}"),
            re.compile(r"AKIA[0-9A-Z]{16}"),
            re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
        )
        for path in (ROOT / "competition").rglob("*"):
            if "__pycache__" in path.parts:
                continue
            if path.is_file() and path.suffix.lower() in {".py", ".sh", ".json", ".yaml", ".yml", ".md", ".jinja"}:
                text = path.read_text(encoding="utf-8", errors="ignore")
                for pattern in patterns:
                    self.assertIsNone(pattern.search(text), path.relative_to(ROOT))
        self.assertFalse((ROOT / ".env").exists())

    def test_required_upstream_files_kept(self):
        for relative in (
            "scripts/training/sft.py",
            "scripts/benchmarks/reference/compare.py",
            "jinja-templates/gpt-oss/gpt-oss-multiturn.jinja",
            "competition/setup.sh",
            "competition/submission.yaml",
        ):
            self.assertTrue((ROOT / relative).is_file(), relative)


class ShellTests(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run(
            ["bash", *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )

    def test_python_files_compile(self):
        files = sorted(SCOPE.glob("*.py")) + sorted((SCOPE / "tests").glob("*.py"))
        for path in files:
            source = path.read_text(encoding="utf-8")
            try:
                compile(source, str(path), "exec")
            except SyntaxError as error:
                self.fail(f"{path}: {error}")

    def test_shell_scripts_are_syntax_valid(self):
        for path in (SCOPE / "run_pipeline.sh", SCOPE / "eval.sh", SCOPE / "compare_gptoss.sh"):
            completed = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True, check=False)
            self.assertEqual(completed.returncode, 0, f"{path}: {completed.stderr}")

    def test_pipeline_dry_run(self):
        completed = self.run_script(
            SCOPE / "run_pipeline.sh",
            "--dry-run",
            "--output-dir",
            "/tmp/ft-gpt-oss-scope-test",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("load_data.py", completed.stdout)
        self.assertIn("scripts/training/sft.py", completed.stdout)
        self.assertIn("compare_gptoss.sh", completed.stdout)
        self.assertIn("REPORT=", completed.stdout)

    def test_eval_dry_run_uses_loader_and_changes_the_seed(self):
        completed = self.run_script(
            SCOPE / "eval.sh",
            "--dry-run",
            "--adapter=",
            "--seed",
            "2",
            "--output-dir",
            "/tmp/ft-gpt-oss-scope-eval-test",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("load_data.py", completed.stdout)
        self.assertIn("evaluate_gptoss.py", completed.stdout)
        self.assertIn("--seed 2", completed.stdout)
        self.assertIn("HF_HUB_DISABLE_IMPLICIT_TOKEN=1", completed.stdout)

    def test_pipeline_output_inside_repository_is_refused(self):
        completed = self.run_script(
            SCOPE / "run_pipeline.sh",
            "--dry-run",
            "--output-dir",
            str(ROOT / "tmp-scope-output"),
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("outside the repository", completed.stderr)

    def test_eval_output_inside_repository_is_refused(self):
        completed = self.run_script(
            SCOPE / "eval.sh",
            "--dry-run",
            "--output-dir",
            str(ROOT / "tmp-scope-output"),
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("outside the repository", completed.stderr)

    def test_compare_refuses_without_adapter(self):
        completed = subprocess.run(
            ["bash", str(SCOPE / "compare_gptoss.sh")],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
            env={"PATH": "/usr/bin:/bin", "OUT": "/tmp/ft-gpt-oss-compare-test"},
        )
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("set ADAPTER", completed.stderr)


class ParserSmokeTests(unittest.TestCase):
    def test_real_harmony_final_is_parsed_and_analysis_is_ignored(self):
        completion = (
            scoring.ANALYSIS_MARKER
            + "The table is selected, so subtract 4 from 9."
            + "<|end|>"
            + scoring.FINAL_MARKER
            + "5"
            + "<|return|>"
        )
        parsed = scoring.parse_completion(completion)
        self.assertEqual(parsed.final_text, "5")
        self.assertTrue(parsed.analysis_text)
        score = scoring.score_row(
            {"id": "smoke", "operation": "difference", "answer": "5", "restricted_values": []},
            parsed,
        )
        self.assertEqual(score.outcome, "correct_answer")
        self.assertTrue(score.strict_correct)
        self.assertTrue(score.tolerant_correct)


if __name__ == "__main__":
    unittest.main()
