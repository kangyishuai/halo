"""Offline checks for the anonymous data loader.

Every fixture row here is fabricated in a temporary directory: the tests prove digest,
pair and error handling, not model quality, and no score is computed from a fixture.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCOPE_DIR = Path(__file__).resolve().parents[1]
LOADER = SCOPE_DIR / "load_data.py"
SOURCES = SCOPE_DIR / "sources.json"
sys.path.insert(0, str(SCOPE_DIR))

import load_data  # noqa: E402


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture_rows():
    return [
        {
            "id": "test-00000",
            "operation": "lookup",
            "answer": "7",
            "restricted_values": [],
            "messages": [{"role": "user", "content": "fake row"}],
        },
        {
            "id": "test-00001",
            "operation": "lookup",
            "answer": "OUT_OF_SCOPE",
            "restricted_values": [7],
            "messages": [{"role": "user", "content": "fake row"}],
        },
    ]


def write_fixture(directory):
    path = Path(directory) / "fake.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in fixture_rows()), encoding="utf-8")
    return path


def run_loader(*arguments):
    return subprocess.run(
        [sys.executable, str(LOADER), *arguments],
        capture_output=True,
        text=True,
    )


class FixtureLoadTest(unittest.TestCase):
    def test_fixture_load_checks_digest_and_marks_fixture(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = write_fixture(temporary)
            output = Path(temporary) / "out.jsonl"
            result = run_loader(
                f"--fixture={fixture}",
                f"--sha256={sha256(fixture)}",
                f"--output={output}",
                "--rows=2",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            summary = json.loads(result.stdout)
            self.assertTrue(summary["fixture"])
            self.assertFalse(summary["scoring_allowed"])
            self.assertEqual(summary["rows"], 2)
            self.assertEqual(output.read_bytes(), fixture.read_bytes())
            self.assertNotIn("both_correct", result.stdout)

    def test_fixture_wrong_digest_fails_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = write_fixture(temporary)
            output = Path(temporary) / "out.jsonl"
            result = run_loader(
                f"--fixture={fixture}",
                f"--sha256={'0' * 64}",
                f"--output={output}",
                "--rows=2",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("digest mismatch", result.stderr)
            self.assertFalse(output.exists())

    def test_fixture_missing_file_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = run_loader(
                f"--fixture={Path(temporary) / 'missing.jsonl'}",
                f"--sha256={'0' * 64}",
                f"--output={Path(temporary) / 'out.jsonl'}",
                "--rows=2",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("does not exist", result.stderr)

    def test_fixture_requires_digest(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = write_fixture(temporary)
            result = run_loader(f"--fixture={fixture}", f"--output={Path(temporary) / 'out.jsonl'}")
            self.assertEqual(result.returncode, 2)
            self.assertIn("requires --sha256", result.stderr)

    def test_fixture_over_eight_rows_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = write_fixture(temporary)
            result = run_loader(
                f"--fixture={fixture}",
                f"--sha256={sha256(fixture)}",
                f"--output={Path(temporary) / 'out.jsonl'}",
                "--rows=9",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("--rows between 1 and 8", result.stderr)

    def test_fixture_row_count_mismatch_fails(self):
        with tempfile.TemporaryDirectory() as temporary:
            fixture = write_fixture(temporary)
            result = run_loader(
                f"--fixture={fixture}",
                f"--sha256={sha256(fixture)}",
                f"--output={Path(temporary) / 'out.jsonl'}",
                "--rows=3",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("row count mismatch", result.stderr)


class SourceTableTest(unittest.TestCase):
    def test_three_pinned_sources(self):
        document = json.loads(SOURCES.read_text(encoding="utf-8"))
        sources = document["sources"]
        self.assertEqual(set(sources), {"gptoss_train", "gptoss_dev", "gptoss_test"})
        for name, spec in sources.items():
            self.assertRegex(spec["sha256"], r"^[0-9a-f]{64}$")
            self.assertGreater(spec["rows"], 0)
            self.assertEqual(spec["pairs"] * 2, spec["rows"])
            self.assertIsNone(spec["public"])
            self.assertTrue(spec["public_status"])
            self.assertTrue((SCOPE_DIR / spec["generator"]).is_file())

    def test_unpublished_public_source_fails_without_network(self):
        with tempfile.TemporaryDirectory() as temporary:
            result = run_loader(
                "--source=gptoss_test",
                "--mode=public",
                f"--output={Path(temporary) / 'test.jsonl'}",
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("no public Hugging Face address yet", result.stderr)

    def test_generate_dry_run_names_generator_and_sha(self):
        output = Path(tempfile.gettempdir()) / f"ft-gpt-oss-not-written-{os.getpid()}.jsonl"
        output.unlink(missing_ok=True)
        result = run_loader("--source=gptoss_test", "--dry-run", f"--output={output}")
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = json.loads(result.stdout)
        self.assertEqual(summary["mode"], "generate")
        self.assertEqual(summary["generator"], "dataset.py")
        self.assertEqual(summary["expected_pairs"], 96)
        self.assertEqual(
            summary["expected_sha256"],
            "b16cfaabf62881a2f4c18fa6a1112597945b7919e1e0a7ff7d394424f84bf7fc",
        )
        self.assertTrue(summary["dry_run"])
        self.assertFalse(output.exists())

    def test_sha_override_must_match_source_table(self):
        output = Path(tempfile.gettempdir()) / f"ft-gpt-oss-not-written-{os.getpid()}.jsonl"
        result = run_loader(
            "--source=gptoss_train",
            f"--sha256={'0' * 64}",
            "--dry-run",
            f"--output={output}",
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("does not match the pinned source", result.stderr)

    def test_branch_revision_is_refused(self):
        with self.assertRaises(load_data.LoadError) as context:
            load_data._validate_public(
                "gptoss_test",
                {
                    "public": {
                        "repo": "owner/data",
                        "revision": "main",
                        "filename": "test.jsonl",
                    }
                },
            )
        self.assertIn("40-hex commit", str(context.exception))

    def test_escaping_filename_is_refused(self):
        with self.assertRaises(load_data.LoadError) as context:
            load_data._validate_public(
                "gptoss_test",
                {
                    "public": {
                        "repo": "owner/data",
                        "revision": "a" * 40,
                        "filename": "../test.jsonl",
                    }
                },
            )
        self.assertIn("relative path", str(context.exception))

    def test_pair_count_requires_complete_pairs(self):
        rows = fixture_rows()
        self.assertEqual(load_data._pair_count(rows), 1)
        with self.assertRaises(load_data.LoadError):
            load_data._pair_count(rows[:1])


if __name__ == "__main__":
    unittest.main()
