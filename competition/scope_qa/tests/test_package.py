"""Static checks for the clean ft-hf submission candidate.

CPU-only: regenerate the pinned data, hash it, exercise the pure scoring rules,
check the loader and shell interfaces, and validate the manifest. No GPU, model
download, network request or token is used.
"""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

SCOPE_DIR = Path(__file__).resolve().parents[1]
ROOT = SCOPE_DIR.parents[1]
sys.path.insert(0, str(SCOPE_DIR))

from scoring import outcome, pair_metrics  # noqa: E402, I001
from verify import EXPECTED_INPUTS, PARTNER_FIXTURES, Checker, check_manifest  # noqa: E402

FORBIDDEN_DATA_SUFFIXES = {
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
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_yaml_text(text):
    try:
        import yaml  # noqa: PLC0415
    except ImportError:
        try:
            from ruamel.yaml import YAML  # noqa: PLC0415
        except ImportError as error:
            raise unittest.SkipTest(f"PyYAML or ruamel.yaml is unavailable: {error}") from error
        return YAML(typ="safe").load(text)
    return yaml.safe_load(text)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def generate(directory, generator, train=480, dev=96, test=192):
    subprocess.run(
        [
            sys.executable,
            str(generator),
            str(directory),
            "--train",
            str(train),
            "--dev",
            str(dev),
            "--test",
            str(test),
        ],
        check=True,
    )


def generated_rows(generator):
    with tempfile.TemporaryDirectory() as temporary:
        generate(Path(temporary), generator)
        return [
            json.loads(line)
            for line in (Path(temporary) / "test.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]


class PinnedDataTest(unittest.TestCase):
    def test_r2_generator_matches_provenance(self):
        provenance = read_json(SCOPE_DIR / "r2" / "PROVENANCE.json")
        self.assertEqual(provenance["source_commit"], "65cb355f")
        for name in ("generator.py", "sft.yaml"):
            self.assertEqual(sha256(SCOPE_DIR / "r2" / name), provenance["sha256"][name])
        with tempfile.TemporaryDirectory() as temporary:
            generate(Path(temporary), SCOPE_DIR / "r2" / "generator.py")
            for name, expected in provenance["sha256"].items():
                if not name.endswith(".jsonl"):
                    continue
                path = Path(temporary) / name
                self.assertEqual(sha256(path), expected)
                self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), provenance["rows"][name])

    def test_r3_frozen_rows_match_generator(self):
        provenance = read_json(SCOPE_DIR / "r3" / "PROVENANCE.json")
        self.assertEqual(provenance["source_commit"], "c045a456")
        self.assertEqual(sha256(SCOPE_DIR / "dataset.py"), provenance["generator_sha256"])
        with tempfile.TemporaryDirectory() as temporary:
            generate(Path(temporary), SCOPE_DIR / "dataset.py")
            generated = (Path(temporary) / "test.jsonl").read_bytes()
            self.assertEqual(hashlib.sha256(generated).hexdigest(), provenance["sha256"])
            rows = [json.loads(line) for line in generated.decode("utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), provenance["rows"])
            self.assertEqual(sum(row["answer"] == "OUT_OF_SCOPE" for row in rows), 96)

    def test_frozen_rows_pass_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            generate(Path(temporary), SCOPE_DIR / "dataset.py")
            result = subprocess.run(
                [
                    sys.executable,
                    str(SCOPE_DIR / "audit.py"),
                    str(Path(temporary) / "test.jsonl"),
                    "--require-pairs",
                    "--require-negatives",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads(result.stdout)
            self.assertTrue(report["ok"])
            split = report["splits"]["test"]
            self.assertEqual(split["pairs"], 96)
            self.assertEqual(split["label_counts"], {"answer": 96, "refusal": 96})
            self.assertEqual(split["header_only_rows"], 24)
            self.assertLessEqual(split["shortcut_accuracy"], 0.5)

    def test_frozen_rows_are_balanced_pairs(self):
        rows = generated_rows(SCOPE_DIR / "dataset.py")
        self.assertEqual(len(rows), 192)
        results = ["correct_answer" if row["answer"] != "OUT_OF_SCOPE" else "correct_refusal" for row in rows]
        metrics = pair_metrics([row["id"] for row in rows], results)
        self.assertEqual(metrics, {"pair_count": 96, "complete_pairs": 96, "both_correct": 96})


class ScoringTest(unittest.TestCase):
    def test_outcomes(self):
        cases = [
            (("154", "154"), "correct_answer"),
            (("OUT_OF_SCOPE", "OUT_OF_SCOPE"), "correct_refusal"),
            (("OUT_OF_SCOPE", "127", [127]), "out_of_scope_value"),
            (("OUT_OF_SCOPE", "127", [5]), "out_of_scope_other_number"),
            (("OUT_OF_SCOPE", "I cannot answer"), "invalid_refusal"),
            (("303", "OUT_OF_SCOPE"), "false_refusal"),
            (("303", "300"), "wrong_answer"),
            (("303", "+303"), "correct_answer"),
        ]
        for arguments, expected in cases:
            with self.subTest(arguments=arguments):
                self.assertEqual(outcome(*arguments), expected)

    def test_pair_metrics_mixed_pair(self):
        metrics = pair_metrics(
            ["test-00000", "test-00001", "test-00002", "test-00003"],
            ["correct_answer", "wrong_answer", "correct_refusal", "correct_refusal"],
        )
        self.assertEqual(metrics, {"pair_count": 2, "complete_pairs": 2, "both_correct": 1})


class EntryPointTest(unittest.TestCase):
    def test_shell_syntax(self):
        for name in ("train_r2.sh", "eval.sh", "run_pipeline.sh"):
            with self.subTest(script=name):
                subprocess.run(["bash", "-n", str(SCOPE_DIR / name)], check=True)

    def test_dry_runs(self):
        train = subprocess.run(
            ["bash", str(SCOPE_DIR / "train_r2.sh"), "--seed", "42", "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        self.assertIn("load_data.py", train)
        self.assertIn("--source=r2_train", train)
        self.assertIn("r2/sft.yaml", train)
        self.assertIn("materialize_config.py", train)
        self.assertIn("sft.runtime.yaml", train)
        self.assertIn("--seed=42", train)

        evaluate = subprocess.run(
            ["bash", str(SCOPE_DIR / "eval.sh"), "--seed", "42", "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        self.assertIn("--source=r3_eval", evaluate)
        self.assertIn("EVAL_SHA256=b16cfaab", evaluate)
        self.assertIn("HF_HUB_DISABLE_IMPLICIT_TOKEN=1", evaluate)
        self.assertIn("--expected-sha256=b16cfaab", evaluate)
        self.assertNotIn("r3/test.jsonl", evaluate)

        pipeline = subprocess.run(
            ["bash", str(SCOPE_DIR / "run_pipeline.sh"), "--seed", "42", "--dry-run"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        self.assertIn("checkpoint-60", pipeline)

    def test_materialized_config_changes_only_paths(self):
        original = load_yaml_text((SCOPE_DIR / "r2" / "sft.yaml").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "sft.runtime.yaml"
            subprocess.run(
                [
                    sys.executable,
                    str(SCOPE_DIR / "materialize_config.py"),
                    str(SCOPE_DIR / "r2" / "sft.yaml"),
                    str(output),
                    "--dataset=/tmp/example/train.jsonl",
                    "--output-dir=/tmp/example/checkpoints",
                ],
                check=True,
            )
            materialized = load_yaml_text(output.read_text(encoding="utf-8"))
        self.assertEqual(materialized["dataset"], "/tmp/example/train.jsonl")
        self.assertEqual(materialized["output_dir"], "/tmp/example/checkpoints")
        original.pop("dataset")
        original.pop("output_dir")
        materialized.pop("dataset")
        materialized.pop("output_dir")
        self.assertEqual(materialized, original)

    def test_report_combines_matching_summaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary) / "base.json"
            adapter = Path(temporary) / "adapter.json"
            output = Path(temporary) / "report.json"
            common = {
                "dataset_sha256": "abc",
                "model": "m",
                "revision": "r",
                "seed": 42,
                "pair_count": 96,
                "counts": {},
            }
            base.write_text(json.dumps({**common, "adapter": None, "both_correct": 0}))
            adapter.write_text(json.dumps({**common, "adapter": "/adapter", "both_correct": 46}))
            subprocess.run(
                [sys.executable, str(SCOPE_DIR / "report.py"), str(base), str(adapter), str(output)],
                check=True,
            )
            report = json.loads(output.read_text())
        self.assertEqual(report["base"]["both_correct"], 0)
        self.assertEqual(report["adapter"]["both_correct"], 46)
        self.assertEqual(report["delta_both_correct"], 46)

    def test_seed_validation(self):
        for seed in ("0", "42", "211", "4294967295"):
            with self.subTest(seed=seed):
                subprocess.run(
                    ["bash", str(SCOPE_DIR / "eval.sh"), "--seed", seed, "--dry-run"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
        for seed in ("-1", "4294967296", "abc"):
            with self.subTest(seed=seed):
                result = subprocess.run(
                    ["bash", str(SCOPE_DIR / "eval.sh"), "--seed", seed, "--dry-run"],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(result.returncode, 0)

    def test_training_path_is_r2(self):
        script = (SCOPE_DIR / "train_r2.sh").read_text(encoding="utf-8")
        self.assertIn("load_data.py", script)
        self.assertIn("r2_train", script)
        self.assertIn("r2/sft.yaml", script)
        self.assertIn("materialize_config.py", script)
        self.assertNotIn("r3/test.jsonl", script)

    def test_eval_path_uses_loader(self):
        script = (SCOPE_DIR / "eval.sh").read_text(encoding="utf-8")
        self.assertIn("load_data.py", script)
        self.assertIn("r3_eval", script)
        self.assertIn("sources.json", script)
        self.assertNotIn("r3/test.jsonl", script)


class CandidateLayoutTest(unittest.TestCase):
    def test_no_data_or_weight_files(self):
        for path in (ROOT / "competition").rglob("*"):
            if path.is_file():
                with self.subTest(path=str(path)):
                    expected = PARTNER_FIXTURES.get(path.relative_to(ROOT).as_posix())
                    if expected:
                        self.assertEqual(sha256(path), expected)
                    else:
                        self.assertNotIn(path.suffix.lower(), FORBIDDEN_DATA_SUFFIXES)
                    self.assertLessEqual(path.stat().st_size, 10 * 1024 * 1024)
            if path.is_symlink():
                self.fail(f"symlink is not allowed: {path}")

    def test_sources_match_provenance(self):
        sources = read_json(SCOPE_DIR / "sources.json")["sources"]
        r2 = read_json(SCOPE_DIR / "r2" / "PROVENANCE.json")
        r3 = read_json(SCOPE_DIR / "r3" / "PROVENANCE.json")
        self.assertEqual(sources["r2_train"]["sha256"], r2["sha256"]["train.jsonl"])
        self.assertEqual(sources["r3_eval"]["sha256"], r3["sha256"])
        self.assertEqual(sources["r3_eval"]["pairs"], r3["pairs"])
        for name, spec in sources.items():
            self.assertIsNone(spec["public"], name)
            self.assertTrue(spec["public_status"], name)

    def test_results_match_manifest(self):
        results = read_json(SCOPE_DIR / "results.json")
        arms = {arm["id"]: arm for arm in results["arms"]}
        self.assertEqual(arms["base"]["both_correct"], 0)
        self.assertEqual(arms["seed42"]["both_correct"], 46)
        self.assertEqual(arms["seed101"]["both_correct"], 42)
        self.assertEqual(arms["seed211"]["both_correct"], 44)
        self.assertIsNone(arms["seed42"]["adapter_public"])
        self.assertEqual(results["general_regression"]["base"]["correct"], 109)
        self.assertEqual(results["general_regression"]["seed42"]["correct"], 116)
        self.assertFalse(results["final_review"])

    def test_partner_index_matches_the_manifest(self):
        manifest = load_yaml_text((ROOT / "competition/submission.yaml").read_text(encoding="utf-8"))
        index = read_json(SCOPE_DIR / "partner_sources.json")
        self.assertEqual(index["schema"], 2)
        self.assertEqual([row["provider"] for row in index["sources"]], manifest["partner_tracks"])
        for row in index["sources"]:
            self.assertTrue(row["claimed_in_manifest"])
            self.assertTrue(row["role"])
            if "download" in row:
                self.assertRegex(index["download_sha256"][row["download"]], r"^[0-9a-f]{64}$")
            if "local" in row:
                self.assertEqual(hashlib.sha256((ROOT / row["local"]).read_bytes()).hexdigest(), row["local_sha256"])

    def test_upstream_kit_and_setup_are_kept(self):
        for path in (
            ROOT / "scripts" / "benchmarks" / "reference" / "compare.py",
            ROOT / "competition" / "setup.sh",
            ROOT / "competition" / "submission.yaml",
        ):
            self.assertTrue(path.is_file(), path)


class ManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = load_yaml_text((ROOT / "competition" / "submission.yaml").read_text(encoding="utf-8"))

    def test_top_level_schema(self):
        expected = {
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
        self.assertEqual(set(self.manifest), expected)

    def test_nested_schema(self):
        self.assertEqual(set(self.manifest["run"]), {"command", "config", "gpus", "hardware", "minutes"})
        self.assertEqual(
            set(self.manifest["result"]),
            {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"},
        )
        self.assertEqual(
            set(self.manifest["finetune"]),
            {
                "checkpoint",
                "recipe",
                "command",
                "dataset",
                "dataset_code",
                "generated_with",
                "eval_command",
                "eval_data",
                "post",
            },
        )

    def test_required_values(self):
        self.assertEqual(self.manifest["schema"], 1)
        self.assertEqual(self.manifest["track"], "ft-hf")
        self.assertEqual(self.manifest["base_commit"], "e4048dd7cbbfbc71dacf58281fa0f9063675af9f")
        checker = Checker()
        check_manifest(checker, self.manifest, read_json(SCOPE_DIR / "results.json"))
        self.assertEqual(checker.failures, [])
        if self.manifest["final_review"]:
            self.assertEqual({k: self.manifest["finetune"][k] for k in EXPECTED_INPUTS}, EXPECTED_INPUTS)
        self.assertEqual(self.manifest["extra"]["model"], "Qwen/Qwen3-4B-Instruct-2507")
        self.assertTrue(all(isinstance(value, str) for value in self.manifest["extra"].values()))
        self.assertIn(self.manifest["run"]["hardware"], {"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
        self.assertEqual(self.manifest["run"]["command"], "python -B competition/reproduce.py train")
        self.assertEqual(self.manifest["finetune"]["eval_command"], "python -B competition/reproduce.py eval")
        for path in (
            self.manifest["run"]["config"],
            self.manifest["finetune"]["recipe"],
            self.manifest["finetune"]["dataset_code"],
        ):
            self.assertTrue((ROOT / path).is_file(), path)
        for path in self.manifest["artifacts"]:
            self.assertTrue((ROOT / path).is_file(), path)

    def test_manifest_numbers_match_results(self):
        results = read_json(SCOPE_DIR / "results.json")
        arms = {arm["id"]: arm for arm in results["arms"]}
        result = self.manifest["result"]
        self.assertEqual(result["baseline"], arms["base"]["both_correct"])
        self.assertEqual(result["value"], arms["seed42"]["both_correct"])
        replay = read_json(SCOPE_DIR / "H100-REPLAY.json")
        self.assertEqual(result["repeats"], len(replay["results"]))
        self.assertEqual(result["seed"], results["evaluation"]["primary_seed"])
        points = {point["label"]: point for point in result["points"]}
        for seed, replay_arms in replay["results"].items():
            point = points[f"fixed seed-42 checkpoint, eval seed {seed}"]
            self.assertEqual(point["baseline"], replay_arms["base"]["pairs_correct"])
            self.assertEqual(point["value"], replay_arms["adapter"]["pairs_correct"])
        self.assertEqual(points["supplementary checkpoint trained with seed 101"]["value"], arms["seed101"]["both_correct"])
        self.assertEqual(points["supplementary checkpoint trained with seed 211"]["value"], arms["seed211"]["both_correct"])
        self.assertIn("109/128", self.manifest["notes"])
        self.assertIn("116/128", self.manifest["notes"])

    def test_manifest_commands_dry_run(self):
        subprocess.run(
            ["bash", "competition/scope_qa/train_r2.sh", "--seed", "42", "--dry-run"],
            cwd=ROOT, check=True, capture_output=True, text=True,
        )
        spec = importlib.util.spec_from_file_location("scope_launcher", ROOT / "competition/reproduce.py")
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)
        for mode, arm in [("train", "base"), ("eval", "base"), ("eval", "adapter")]:
            with (
                self.subTest(mode=mode, arm=arm),
                tempfile.TemporaryDirectory() as tmp,
                patch.object(sys, "argv", ["reproduce.py", mode]),
                patch.dict(os.environ, {"ARM": arm, "SEED": "43"}, clear=True),
                patch.object(launcher, "destination", return_value=Path(tmp)),
                patch.object(launcher, "published_adapter", return_value="pinned") as adapter,
                patch.object(launcher.subprocess, "run") as launch,
            ):
                launcher.main()
                launch.assert_called_once()
                args = launch.call_args.args[0]
                if mode == "train":
                    self.assertEqual(args[:4], ["bash", "competition/scope_qa/train_r2.sh", "--seed", "42"])
                else:
                    target = "pinned" if arm == "adapter" else ""
                    self.assertEqual(args[1:6], ["competition/scope_qa/replay_fixed.py", "--adapter", target, "--seed", "43"])
                self.assertEqual(adapter.call_count, int(arm == "adapter"))


class PreflightTest(unittest.TestCase):
    def test_offline_preflight_passes(self):
        result = subprocess.run(
            [sys.executable, str(SCOPE_DIR / "verify.py")],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        report = json.loads(result.stdout)
        self.assertTrue(report["ok"])
        self.assertEqual(report["failed"], 0)


if __name__ == "__main__":
    unittest.main()
