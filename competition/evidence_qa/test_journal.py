"""Failure-injection CPU tests for the append-only evaluation journal."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import journal

IDS = ["row-a", "row-b", "row-c", "row-d"]


def identity(*, max_new_tokens: int = 64, ids: list[str] | None = None) -> dict:
    row_ids = list(IDS if ids is None else ids)
    return {
        "schema": journal.SCHEMA,
        "data": {
            "split": "test",
            "sha256": "split-bytes",
            "rows": len(row_ids),
            "row_ids": row_ids,
            "row_ids_sha256": journal.row_order_digest(row_ids),
        },
        "model": {"id": "nvidia/example", "revision": "0123456789abcdef"},
        "decode": {
            "dtype": "bfloat16",
            "attn_implementation": "sdpa",
            "max_length": 2048,
            "max_new_tokens": max_new_tokens,
            "seed": 20261210,
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "enable_thinking": False,
            "prompt_mode": "full_no_truncation",
        },
        "template": {"tokenizer": "nvidia/example", "trust_remote_code": False, "chat_template_sha256": "template"},
        "arms": {
            "base": {"arm": "base", "adapter": None},
            "adapter": {"arm": "adapter", "adapter": {"sha256": "adapter", "files": {}}},
        },
    }


def predictions(arm: str, ids: list[str]) -> list[dict]:
    return [
        {
            "id": row_id,
            "response": f"{arm}:{row_id}",
            "prompt_sha256": f"prompt:{row_id}",
            "prompt_tokens": 3,
            "arm": arm,
        }
        for row_id in ids
    ]


class JournalIdentityTests(unittest.TestCase):
    """The journal must name one evaluation and refuse every other one."""

    def test_round_trip_and_identity_digest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = journal.EvaluationJournal(Path(directory) / "resume")
            pending.open(identity(), resume=False)
            self.assertTrue(pending.exists)
            pending.verify_identity(identity())
            self.assertEqual(pending.row_ids, IDS)

    def test_a_changed_parameter_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = journal.EvaluationJournal(Path(directory) / "resume")
            pending.open(identity(), resume=False)
            with self.assertRaisesRegex(journal.JournalError, "decode.max_new_tokens"):
                pending.verify_identity(identity(max_new_tokens=32))

    def test_a_changed_sample_order_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = journal.EvaluationJournal(Path(directory) / "resume")
            pending.open(identity(), resume=False)
            with self.assertRaisesRegex(journal.JournalError, "data.row_ids"):
                pending.verify_identity(identity(ids=list(reversed(IDS))))

    def test_a_second_journal_without_resume_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = journal.EvaluationJournal(Path(directory) / "resume")
            pending.open(identity(), resume=False)
            with self.assertRaisesRegex(journal.JournalError, "pass --resume"):
                pending.open(identity(), resume=False)

    def test_resume_without_a_journal_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = journal.EvaluationJournal(Path(directory) / "resume")
            with self.assertRaisesRegex(journal.JournalError, "no resume journal"):
                pending.open(identity(), resume=True)

    def test_initialization_retries_after_an_interrupted_identity_write(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "resume"
            root.mkdir()
            (root / ".identity.json.tmp").write_text('{"schema": ', encoding="utf-8")
            pending = journal.EvaluationJournal(root)
            pending.open(identity(), resume=False)
            pending.verify_identity(identity())
            self.assertEqual(pending.load_arm("base", IDS).rows, [])

    def test_batches_without_an_identity_are_never_adopted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "resume"
            (root / "base").mkdir(parents=True)
            (root / "base" / "batch-000000-000002.jsonl").write_text("{}\n", encoding="utf-8")
            pending = journal.EvaluationJournal(root)
            with self.assertRaisesRegex(journal.JournalError, "files but no identity"):
                pending.open(identity(), resume=False)
            with self.assertRaisesRegex(journal.JournalError, "files but no identity"):
                pending.open(identity(), resume=True)

    def test_an_invalid_identity_file_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "resume"
            root.mkdir(parents=True)
            (root / "identity.json").write_text("not json\n", encoding="utf-8")
            with self.assertRaisesRegex(journal.JournalError, "not JSON"):
                journal.EvaluationJournal(root).verify_identity(identity())

    def test_a_corrupt_identity_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            pending = journal.EvaluationJournal(Path(directory) / "resume")
            pending.open(identity(), resume=False)
            payload = json.loads(pending.identity_path.read_text(encoding="utf-8"))
            payload["model"]["revision"] = "f" * 40
            pending.identity_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(journal.JournalError, "corrupt"):
                journal.EvaluationJournal(Path(directory) / "resume").verify_identity(identity())


class JournalBatchTests(unittest.TestCase):
    """A resume may extend a contiguous identity-matching prefix and nothing else."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / "resume"
        self.pending = journal.EvaluationJournal(self.root)
        self.pending.open(identity(), resume=False)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_contiguous_batches_resume_at_the_next_row(self) -> None:
        rows = predictions("base", IDS)
        self.pending.write_batch("base", 0, rows[:2])
        self.pending.write_batch("base", 2, rows[2:])
        progress = self.pending.load_arm("base", IDS)
        self.assertEqual(progress.rows, rows)
        self.assertFalse(progress.complete)
        self.pending.mark_complete("base", rows)
        self.assertTrue(self.pending.load_arm("base", IDS).complete)

    def test_a_truncated_batch_is_refused(self) -> None:
        rows = predictions("base", IDS)
        self.pending.write_batch("base", 0, rows[:2])
        target = self.root / "base" / "batch-000002-000004.jsonl"
        target.write_text(json.dumps(rows[2]) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "truncated or corrupt"):
            self.pending.load_arm("base", IDS)

    def test_a_gap_is_refused(self) -> None:
        rows = predictions("base", IDS)
        path = self.root / "base" / "batch-000002-000004.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows[2:]), encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "missing or overlapping"):
            self.pending.load_arm("base", IDS)

    def test_a_gap_cannot_be_written(self) -> None:
        rows = predictions("base", IDS)
        with self.assertRaisesRegex(journal.JournalError, "do not extend the journal"):
            self.pending.write_batch("base", 2, rows[2:])

    def test_an_overlap_is_refused(self) -> None:
        rows = predictions("base", IDS)
        self.pending.write_batch("base", 0, rows[:2])
        target = self.root / "base" / "batch-000001-000003.jsonl"
        target.write_text("".join(json.dumps(row) + "\n" for row in rows[1:3]), encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "missing or overlapping"):
            self.pending.load_arm("base", IDS)

    def test_a_duplicate_row_id_is_refused(self) -> None:
        rows = predictions("base", IDS)
        rows[1]["id"] = rows[0]["id"]
        path = self.root / "base" / "batch-000000-000002.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]), encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "sample order changed"):
            self.pending.load_arm("base", IDS)

    def test_the_other_arm_is_refused(self) -> None:
        rows = predictions("adapter", IDS)
        path = self.root / "base" / "batch-000000-000002.jsonl"
        path.parent.mkdir(parents=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows[:2]), encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "mix the base and adapter arms"):
            self.pending.load_arm("base", IDS)

    def test_a_different_batch_is_never_overwritten(self) -> None:
        rows = predictions("base", IDS)
        self.pending.write_batch("base", 0, rows[:2])
        changed = predictions("base", IDS)
        changed[0]["response"] = "different"
        with self.assertRaisesRegex(journal.JournalError, "refusing to overwrite"):
            self.pending.write_batch("base", 0, changed[:2])
        self.assertEqual(self.pending.load_arm("base", IDS).rows, rows[:2])

    def test_a_complete_marker_needs_every_batch(self) -> None:
        rows = predictions("base", IDS)
        self.pending.write_batch("base", 0, rows[:2])
        with self.assertRaisesRegex(journal.JournalError, "needs 4 rows, not 2"):
            self.pending.mark_complete("base", rows[:2])

    def test_a_complete_marker_without_all_batches_is_refused(self) -> None:
        rows = predictions("base", IDS)
        self.pending.write_batch("base", 0, rows[:2])
        self.pending.write_batch("base", 2, rows[2:])
        self.pending.mark_complete("base", rows)
        (self.root / "base" / "batch-000002-000004.jsonl").unlink()
        with self.assertRaisesRegex(journal.JournalError, "complete but only"):
            self.pending.load_arm("base", IDS)

    def test_final_prediction_file_is_never_overwritten(self) -> None:
        rows = predictions("base", IDS)
        path = Path(self.directory.name) / "base.predictions.jsonl"
        journal.write_jsonl_once(path, rows)
        journal.write_jsonl_once(path, rows)
        changed = predictions("base", IDS)
        changed[0]["response"] = "different"
        with self.assertRaisesRegex(journal.JournalError, "refusing to overwrite"):
            journal.write_jsonl_once(path, changed)
        self.assertEqual(journal.read_jsonl(path), rows)

    def test_a_corrupt_jsonl_line_names_its_line(self) -> None:
        path = Path(self.directory.name) / "bad.jsonl"
        path.write_text('{"id": "row-a"}\nnot json\n', encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "bad.jsonl:2"):
            journal.read_jsonl(path)


class JournalPinTests(unittest.TestCase):
    """The auxiliary digests must change with the bytes they pin."""

    def test_adapter_digest_follows_file_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            adapter = Path(directory)
            (adapter / "adapter_config.json").write_text('{"peft_type": "LORA"}', encoding="utf-8")
            (adapter / "adapter_model.safetensors").write_bytes(b"weights")
            first = journal.adapter_digest(adapter)
            (adapter / "adapter_model.safetensors").write_bytes(b"different")
            second = journal.adapter_digest(adapter)
            self.assertEqual(sorted(first["files"]), ["adapter_config.json", "adapter_model.safetensors"])
            self.assertNotEqual(first["sha256"], second["sha256"])

    def test_an_empty_adapter_directory_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(journal.JournalError):
            journal.adapter_digest(Path(directory))

    def test_template_and_order_digests_pin_their_values(self) -> None:
        class FakeTokenizer:
            chat_template = "template-a"

        self.assertEqual(journal.template_digest(FakeTokenizer()), journal.digest_value("template-a"))
        FakeTokenizer.chat_template = "template-b"
        self.assertNotEqual(journal.template_digest(FakeTokenizer()), journal.digest_value("template-a"))
        self.assertNotEqual(journal.row_order_digest(["a", "b"]), journal.row_order_digest(["b", "a"]))

    def test_a_tokenizer_without_a_template_is_refused(self) -> None:
        class FakeTokenizer:
            chat_template = None

        with self.assertRaisesRegex(journal.JournalError, "no chat_template"):
            journal.template_digest(FakeTokenizer())


if __name__ == "__main__":
    unittest.main()
