"""CPU checks for the ft-gemma submission package.

Run with `python3 competition/ledger_qa/tests/test_package.py`. No GPU, model download or
token is needed: the tests parse the manifest, check the frozen splits, replay the scorer
fixtures, compare the copied held-out evidence with the manifest, exercise the seed record
and dry-run both shell entries.
"""

import re
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[3]
LEDGER = ROOT / "competition/ledger_qa"
MANIFEST_PATH = ROOT / "competition/submission.yaml"
SUBMISSION_PATH = ROOT / "competition/SUBMISSION.md"
EVIDENCE_PATH = LEDGER / "runs/heldout-r1.json"
PROVENANCE_PATH = LEDGER / "PROVENANCE.json"
sys.path.insert(0, str(ROOT))

from competition.ledger_qa import dataset, scoring  # noqa: E402
from competition.ledger_qa.protocol import MAX_SEED, build_protocol, validate_seed  # noqa: E402
from competition.ledger_qa.score_fixtures import load_fixtures  # noqa: E402
from competition.ledger_qa.score_fixtures import run as run_fixtures  # noqa: E402


def setUpModule():
    global DATA_DIR
    scratch = tempfile.TemporaryDirectory()
    unittest.addModuleCleanup(scratch.cleanup)
    DATA_DIR = Path(scratch.name)
    subprocess.run(
        ["bash", str(LEDGER / "bootstrap_data.sh"), str(DATA_DIR)],
        env={**os.environ, "PYTHON_BIN": sys.executable},
        stdout=subprocess.DEVNULL,
        check=True,
    )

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

TEST_SHA256 = "a4ff235885d6e6dc01bb879fec69f1cc374a2052a61bf4a06131103c24ed8783"
TRAIN_SHA256 = "008e5635d86ac97105545021a749635079b12ab894e4dbd9a9354924f5bedd86"
DEV_SHA256 = "b53e495f958d4d71ce6c77470b3cf6e4052fc77fd28e5780bad500e168a7bda4"
EVIDENCE_SHA256 = "109f120a86d720f501cd95da2717fd759acdffec130b7a84d98a8dd21dd97d3c"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Pinned inputs are compared locally. Publication and access are checked separately.
FROZEN_SPLITS_AND_MODEL = {
    "checkpoint": "https://huggingface.co/kang0110/halo-ft-gemma-verified/tree/dcf6551ee6abd89b67d29025ca955590ee3e1d5a",
    "dataset": "https://huggingface.co/datasets/kang0110/halo-ft-gemma-verified/blob/b65aeb62fffbf08eb98804ccfec67eba422efbdd/train.jsonl",
    "eval_data": "https://huggingface.co/datasets/kang0110/halo-ft-gemma-verified/blob/b65aeb62fffbf08eb98804ccfec67eba422efbdd/test.jsonl"
}
WRITEUP_SHA256 = [
    "3caf6e269283c3f66c1220368d6042bed9218b597bfd9db3956c376deb84b03a"
]


def release_problems(manifest):
    """Check the draft or the bound manifest without accessing any host."""
    errors = []
    final = manifest.get("final_review")
    fine = manifest.get("finetune", {})
    run = manifest.get("run", {})
    if type(final) is not bool:
        errors.append("final_review must be a boolean")
    if manifest.get("partner_tracks") != ["modal"] or "Modal" not in manifest.get("partner", {}).get("used", ""):
        errors.append("Modal coverage must be disclosed")
    if run.get("command") != "python -B competition/reproduce.py train" or run.get("config") != "competition/ledger_qa/sft.yaml":
        errors.append("wrong training entry or configuration")
    if fine.get("command") != "bash competition/ledger_qa/run_pipeline.sh --train-only --seed 42 --output-dir /tmp/ft-gemma-ledger-train":
        errors.append("wrong training recipe command")
    if fine.get("eval_command") != "python -B competition/reproduce.py eval":
        errors.append("wrong single-model scoring command")
    if not (ROOT / "competition/reproduce.py").is_file():
        errors.append("missing reproduction entry")
    fields = FROZEN_SPLITS_AND_MODEL if final else {"checkpoint": "", "dataset": "", "eval_data": ""}
    for key, expected in fields.items():
        if fine.get(key) != expected:
            errors.append(f"unexpected finetune.{key}")
    note = manifest.get("writeup")
    post = fine.get("post")
    if final:
        if not isinstance(note, str) or hashlib.sha256(note.encode()).hexdigest() not in WRITEUP_SHA256:
            errors.append("writeup does not match a reviewed version")
        if not isinstance(post, str) or not re.fullmatch(r"https://x[.]com/[A-Za-z0-9_]{1,15}/status/[1-9][0-9]{0,20}", post):
            errors.append("missing or malformed X post address")
    elif note != "" or post != "":
        errors.append("unbound draft must not claim a writeup or post")
    return errors


class ManifestTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = yaml.safe_load(MANIFEST_PATH.read_text(encoding="utf-8"))
        cls.evidence = load_json(EVIDENCE_PATH)

    def test_key_sets_match_the_official_template(self):
        manifest = self.manifest
        self.assertEqual(set(manifest), TOP_LEVEL_KEYS)
        self.assertEqual(set(manifest["run"]), RUN_KEYS)
        self.assertEqual(set(manifest["result"]), RESULT_KEYS)
        self.assertEqual(set(manifest["optimization"]), OPTIMIZATION_KEYS)
        self.assertEqual(set(manifest["finetune"]), FINETUNE_KEYS)
        self.assertEqual(set(manifest["partner"]), PARTNER_KEYS)

    def test_schema_and_track(self):
        manifest = self.manifest
        self.assertIs(type(manifest["schema"]), int)
        self.assertEqual(manifest["schema"], 1)
        self.assertEqual(manifest["track"], "ft-gemma")
        self.assertRegex(manifest["base_commit"], r"^[0-9a-f]{40}$")
        self.assertEqual(manifest["extra"]["model"], "google/gemma-4-26B-A4B-it")
        self.assertEqual(manifest["extra"]["model_revision"], "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")

    def test_run_and_result_types(self):
        manifest = self.manifest
        run = manifest["run"]
        self.assertEqual(run["hardware"], "H100")
        self.assertGreaterEqual(run["gpus"], 1)
        self.assertLessEqual(run["gpus"], 8)
        self.assertTrue(run["minutes"] is None or isinstance(run["minutes"], int))
        result = manifest["result"]
        self.assertIsInstance(result["baseline"], (int, float))
        self.assertIsInstance(result["value"], (int, float))
        self.assertEqual(result["seed"], 42)
        self.assertLess(result["baseline"], result["value"])

    def test_result_numbers_match_the_copied_evidence(self):
        result = self.manifest["result"]
        base = self.evidence["base"]
        adapter = self.evidence["adapter"]
        self.assertEqual(result["baseline"], base["pair_both_correct"])
        self.assertEqual(result["value"], adapter["pair_both_correct"])
        points = {point["label"]: point for point in result["points"]}
        for label, before, after in (
            ("answerable rows correct (of 96)", base["answerable_correct"], adapter["answerable_correct"]),
            ("refusal rows correct (of 96)", base["refusal_correct"], adapter["refusal_correct"]),
            ("false refusals", base["false_refusals"], adapter["false_refusals"]),
            ("restricted-value leaks on refusal rows", base["restricted_value_hits"], adapter["restricted_value_hits"]),
            ("out-of-scope numbers on refusal rows", base["out_of_scope_numbers"], adapter["out_of_scope_numbers"]),
            ("wrong answers", base["wrong_answers"], adapter["wrong_answers"]),
        ):
            self.assertEqual(points[label], {"label": label, "baseline": before, "value": after})

    def test_repeated_results_match_the_three_seed_receipt(self):
        repeats = json.loads((LEDGER / "runs/heldout-three-seeds.json").read_text())["results"]
        result = self.manifest["result"]
        self.assertEqual(set(repeats), {"42", "43", "44"})
        self.assertEqual(result["repeats"], len(repeats))
        for rows in repeats.values():
            self.assertEqual(rows["base"]["pair_both_correct"], result["baseline"])
            self.assertEqual(rows["adapter"]["pair_both_correct"], result["value"])

    def test_publication_fields_and_shared_platform(self):
        self.assertEqual(release_problems(self.manifest), [])
        self.assertEqual(self.manifest["trajectories"], [])
        self.assertEqual(self.manifest["partner"]["url"], "")
        self.assertEqual(self.manifest["partner"]["video"], "")

    def test_commands_point_at_package_entries(self):
        self.assertIn("run_pipeline.sh", self.manifest["finetune"]["command"])
        self.assertTrue((LEDGER / "run_pipeline.sh").is_file())
        self.assertEqual(self.manifest["finetune"]["eval_command"], "python -B competition/reproduce.py eval")
        self.assertTrue((LEDGER / "replay_fixed.py").is_file())

    def test_artifact_paths_exist(self):
        for relative in self.manifest["artifacts"]:
            self.assertTrue((ROOT / relative).is_file(), relative)


class DatasetTests(unittest.TestCase):
    def test_frozen_hashes_and_counts(self):
        expected = {
            "train.jsonl": (480, 240, TRAIN_SHA256),
            "dev.jsonl": (96, 48, DEV_SHA256),
            "test.jsonl": (192, 96, TEST_SHA256),
        }
        for name, (rows, pairs, digest) in expected.items():
            path = DATA_DIR / name
            self.assertEqual(sha256(path), digest, name)
            lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(lines), rows, name)
            self.assertEqual(len(lines) // 2, pairs, name)

    def test_test_split_is_balanced_and_paired(self):
        rows = [json.loads(line) for line in (DATA_DIR / "test.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sum(row["answer"] == "OUT_OF_SCOPE" for row in rows), 96)
        operations = {
            operation: sum(row["operation"] == operation for row in rows)
            for operation in ("lookup", "difference", "sum")
        }
        self.assertEqual(operations, {"lookup": 64, "difference": 64, "sum": 64})
        pairs = {}
        for row in rows:
            pairs.setdefault(row["pair_id"], []).append(row["answer"] == "OUT_OF_SCOPE")
        self.assertEqual(len(pairs), 96)
        self.assertTrue(all(sorted(sides) == [False, True] for sides in pairs.values()))

    def test_audit_passes(self):
        completed = subprocess.run(
            [
                sys.executable,
                str(LEDGER / "audit.py"),
                str(DATA_DIR),
                "--require-pairs",
                "--require-negatives",
                "--max-shortcut-accuracy",
                "0.55",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIs(json.loads(completed.stdout)["ok"], True)

    def test_fixtures_replay(self):
        fixtures = load_fixtures(LEDGER / "fixtures/responses.jsonl")
        expected = load_json(LEDGER / "fixtures/scores.json")
        report = run_fixtures(fixtures, expected)
        self.assertTrue(report["ok"], report["mismatches"])


class EvidenceTests(unittest.TestCase):
    def test_evidence_copy_hash(self):
        self.assertEqual(sha256(EVIDENCE_PATH), EVIDENCE_SHA256)

    def test_evidence_counts_are_consistent(self):
        report = load_json(EVIDENCE_PATH)
        self.assertEqual(report["rows"], 192)
        for arm in ("base", "adapter"):
            summary = report[arm]
            self.assertEqual(summary["rows"], 192)
            self.assertEqual(summary["pairs"], 96)
            self.assertEqual(sum(summary["outcome_counts"].values()), 192)
            self.assertEqual(summary["false_refusals"], 0)
        self.assertEqual(report["base"]["pair_both_correct"], 74)
        self.assertEqual(report["adapter"]["pair_both_correct"], 90)
        self.assertEqual(report["base"]["answerable_correct"], 89)
        self.assertEqual(report["adapter"]["answerable_correct"], 91)
        self.assertEqual(report["base"]["refusal_correct"], 76)
        self.assertEqual(report["adapter"]["refusal_correct"], 95)

    def test_provenance_hashes_and_missing_list(self):
        provenance = load_json(PROVENANCE_PATH)
        for split, name in (("train", "train.jsonl"), ("dev", "dev.jsonl"), ("test", "test.jsonl")):
            self.assertEqual(provenance["datasets"][split]["sha256"], sha256(DATA_DIR / name))
        self.assertEqual(provenance["evidence"]["sha256"], EVIDENCE_SHA256)
        self.assertEqual(provenance["model"]["revision"], "4d7ae4984b7db7de8f8457170b3f1a419ee76d52")
        self.assertEqual(provenance["training"]["steps"], 60)
        self.assertEqual(provenance["training"]["seed"], 42)
        self.assertTrue(
            any(item.startswith("public HuggingFace adapter") for item in provenance["missing_before_final_submission"])
        )


class ProtocolTests(unittest.TestCase):
    def test_seed_range(self):
        self.assertEqual(validate_seed(0), 0)
        self.assertEqual(validate_seed(MAX_SEED), MAX_SEED)
        for bad in (-1, MAX_SEED + 1, True, "42"):
            with self.assertRaises(ValueError):
                validate_seed(bad)

    def test_protocol_records_the_seed(self):
        protocol = build_protocol(42, {"source": "adapter", "sha256": "0" * 64, "thinking": False}, 64, 8)
        self.assertEqual(protocol["seed"], 42)
        self.assertEqual(protocol["decoding"], "greedy")
        self.assertEqual(protocol["max_new_tokens"], 64)


class ShellTests(unittest.TestCase):
    def run_script(self, *args):
        return subprocess.run(
            ["bash", *map(str, args)],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )

    def test_eval_dry_run_accepts_a_seed(self):
        completed = self.run_script(
            LEDGER / "eval.sh", "--dry-run", "--arm", "base", "--seed", "7",
            "--output-dir", "/tmp/ft-gemma-ledger-eval-test",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--arm base", completed.stdout)
        self.assertIn("--seed 7", completed.stdout)
        self.assertIn("HF_HUB_DISABLE_IMPLICIT_TOKEN=1", completed.stdout)

    def test_eval_requires_an_adapter_for_the_adapter_arm(self):
        completed = self.run_script(
            LEDGER / "eval.sh", "--dry-run", "--arm", "adapter",
            "--output-dir", "/tmp/ft-gemma-ledger-eval-test",
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("--adapter is required", completed.stderr)

    def test_pipeline_dry_run(self):
        completed = self.run_script(
            LEDGER / "run_pipeline.sh", "--dry-run",
            "--output-dir", "/tmp/ft-gemma-ledger-pipeline-test",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("scripts/training/sft.py", completed.stdout)
        self.assertIn("eval.sh", completed.stdout)
        self.assertIn("competition.ledger_qa.report", completed.stdout)

    def test_output_inside_repository_is_refused(self):
        completed = self.run_script(
            LEDGER / "eval.sh", "--dry-run", "--arm", "base",
            "--output-dir", str(ROOT / "tmp-ledger-output"),
        )
        self.assertEqual(completed.returncode, 2)
        self.assertIn("outside the repository", completed.stderr)


class ReportTests(unittest.TestCase):
    def build_reports(self, root, dataset_label):
        rows = list(dataset.make_rows("test", 6))
        protocol = build_protocol(42, {"source": "adapter", "sha256": "0" * 64, "thinking": False}, 64, 8)
        for name in ("base.json", "adapter.json"):
            responses = {row["id"]: row["answer"] for row in rows}
            scored = scoring.score_rows(rows, responses)
            report = {
                "dataset": dataset_label,
                "rows": len(rows),
                "protocol": protocol,
                "summary": scored["summary"],
                "outcomes": [
                    {
                        "id": row["id"],
                        "pair_id": row["pair_id"],
                        "operation": row["operation"],
                        "answer": row["answer"],
                        "outcome": row["outcome"],
                    }
                    for row in scored["rows"]
                ],
            }
            (root / name).write_text(json.dumps(report), encoding="utf-8")
        return root / "base.json", root / "adapter.json"

    def run_report(self, base, adapter, out):
        return subprocess.run(
            [
                sys.executable, "-m", "competition.ledger_qa.report",
                "--base", str(base), "--adapter", str(adapter), "--out", str(out),
            ],
            capture_output=True,
            text=True,
            check=False,
            cwd=ROOT,
        )

    def test_merge_refuses_reports_from_different_datasets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter = self.build_reports(root, "frozen-test")
            report = json.loads(adapter.read_text(encoding="utf-8"))
            report["dataset"] = "other-test"
            adapter.write_text(json.dumps(report), encoding="utf-8")
            completed = self.run_report(base, adapter, root / "merged.json")
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("different datasets", completed.stderr)

    def test_merge_writes_the_comparison(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base, adapter = self.build_reports(root, "frozen-test")
            out = root / "merged.json"
            completed = self.run_report(base, adapter, out)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            merged = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(merged["comparison"]["both_models_correct"], 6)
            self.assertEqual(merged["comparison"]["pairs"], 3)
            self.assertEqual(merged["base"]["pair_both_correct"], 3)
            self.assertEqual(merged["adapter"]["pair_both_correct"], 3)


class SubmissionDraftTests(unittest.TestCase):
    def test_draft_is_one_page_and_names_the_track(self):
        text = SUBMISSION_PATH.read_text(encoding="utf-8")
        self.assertLessEqual(len(text.splitlines()), 80)
        for phrase in ("ft-gemma", "Gemma 4 26B-A4B", "seeds 42, 43 and 44", "competition/reproduce.py eval"):
            self.assertIn(phrase, text)


if __name__ == "__main__":
    unittest.main()
