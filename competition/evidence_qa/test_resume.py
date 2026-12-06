"""End-to-end CPU tests for batched saving and exact resume in evaluate.py."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import evaluate
import journal

SCRIPT_DIR = Path(__file__).resolve().parent
SOURCE_ROWS = SCRIPT_DIR / "data" / "test.jsonl"


class FakeTensor:
    """The part of a token tensor that encoded_sha256 reads."""

    dtype = "torch.int64"
    shape = (1, 3)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return SimpleNamespace(tobytes=lambda: b"prompt-bytes")


class FakeTokenizer:
    """The part of a tokenizer that identity pinning and generation read."""

    chat_template = "fake-chat-template"
    pad_token_id = 0


def fake_encode(tokenizer, messages, max_length, *, thinking=True):
    """Encode to a stable tag so a test can tell which rows were generated."""
    tag = hashlib.sha256(messages[-1]["content"].encode("utf-8")).hexdigest()[:16]
    return {"input_ids": FakeTensor(), "tag": tag}


def fake_generate(model, tokenizer, encoded, *, device, max_new_tokens, use_cache):
    """Generate a tagged response and raise on the row named by the test's preemption hook."""
    state = fake_generate.state
    if state["fail_on"] == encoded["tag"] and model == "adapter-model":
        raise RuntimeError("simulated preemption")
    state["calls"].append((model, encoded["tag"]))
    return f"CITE: NONE\nANSWER: INSUFFICIENT ({encoded['tag']})"


fake_generate.state = {"fail_on": None, "calls": []}


def namespace(output: Path, adapter: Path, *, resume: bool = False, save_every: int = 2) -> argparse.Namespace:
    return argparse.Namespace(
        model=evaluate.DEFAULT_MODEL,
        revision=evaluate.DEFAULT_REVISION,
        data=output.parent / "data",
        split="test",
        dtype=evaluate.DEFAULT_DTYPE,
        attn_implementation=evaluate.DEFAULT_ATTN_IMPLEMENTATION,
        device="cpu",
        max_length=evaluate.DEFAULT_MAX_LENGTH,
        max_new_tokens=evaluate.DEFAULT_MAX_NEW_TOKENS,
        seed=evaluate.DEFAULT_SEED,
        limit=4,
        no_thinking=True,
        use_cache=True,
        adapter=str(adapter),
        output=output,
        reuse_base=None,
        save_every=save_every,
        resume=resume,
    )


def make_adapter(directory: Path) -> Path:
    adapter = directory / "checkpoint-60"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": evaluate.DEFAULT_MODEL,
                "revision": evaluate.DEFAULT_REVISION,
                "peft_type": "LORA",
            }
        ),
        encoding="utf-8",
    )
    (adapter / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    return adapter


def make_rows(directory: Path) -> list[dict]:
    rows = [json.loads(line) for line in SOURCE_ROWS.read_text(encoding="utf-8").splitlines()[:4]]
    directory.mkdir(parents=True)
    (directory / "test.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    return rows


def run_with_fakes(args: argparse.Namespace) -> dict:
    fake_torch = types.ModuleType("torch")
    fake_torch.manual_seed = lambda seed: None
    with (
        mock.patch.dict(sys.modules, {"torch": fake_torch}),
        mock.patch.object(evaluate, "_resolve_device", return_value="cpu"),
        mock.patch.object(evaluate, "_load_tokenizer", return_value=FakeTokenizer()),
        mock.patch.object(evaluate, "_load_base_model", return_value="base-model"),
        mock.patch.object(evaluate, "_load_adapter_model", return_value="adapter-model"),
        mock.patch.object(evaluate, "_release_model", return_value=None),
        mock.patch.object(evaluate, "encode_prompt", side_effect=fake_encode),
        mock.patch.object(evaluate, "generate_response", side_effect=fake_generate),
    ):
        return evaluate.run(args)


class ResumeRunTests(unittest.TestCase):
    """A preempted adapter arm continues at the first missing row and never rewrites a batch."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.rows = make_rows(self.root / "data")
        self.adapter = make_adapter(self.root)
        self.output = self.root / "eval"
        fake_generate.state = {"fail_on": None, "calls": []}

    def tearDown(self) -> None:
        self.directory.cleanup()

    def test_resume_after_a_preemption_starts_at_the_next_row(self) -> None:
        tags = [fake_encode(None, row["messages"], 0)["tag"] for row in self.rows]
        fake_generate.state["fail_on"] = tags[2]
        with self.assertRaisesRegex(RuntimeError, "simulated preemption"):
            run_with_fakes(namespace(self.output, self.adapter))
        self.assertEqual(
            fake_generate.state["calls"],
            [("base-model", tag) for tag in tags]
            + [
                ("adapter-model", tags[0]),
                ("adapter-model", tags[1]),
            ],
        )
        first_batch = self.output / "resume" / "adapter" / "batch-000000-000002.jsonl"
        self.assertTrue(first_batch.is_file())
        partial = journal.read_jsonl(first_batch)

        fake_generate.state = {"fail_on": None, "calls": []}
        comparison = run_with_fakes(namespace(self.output, self.adapter, resume=True))

        self.assertEqual(
            fake_generate.state["calls"],
            [("adapter-model", tags[2]), ("adapter-model", tags[3])],
        )
        predictions = journal.read_jsonl(self.output / "adapter.predictions.jsonl")
        self.assertEqual(len(predictions), 4)
        self.assertEqual(predictions[:2], partial)
        self.assertEqual(comparison["run"]["rows"], 4)
        self.assertTrue(comparison["same_prompts"])
        self.assertTrue((self.output / "resume" / "base" / "complete.json").is_file())
        self.assertTrue((self.output / "resume" / "adapter" / "complete.json").is_file())

    def test_the_ordinary_run_writes_no_journal(self) -> None:
        run_with_fakes(namespace(self.output, self.adapter, save_every=None))
        self.assertFalse((self.output / "resume").exists())
        self.assertEqual(len(journal.read_jsonl(self.output / "base.predictions.jsonl")), 4)
        self.assertEqual(len(journal.read_jsonl(self.output / "adapter.predictions.jsonl")), 4)

    def test_the_ordinary_run_needs_none_of_the_new_flags(self) -> None:
        args = namespace(self.output, self.adapter, save_every=None)
        for name in ("save_every", "resume", "reuse_base"):
            delattr(args, name)
        run_with_fakes(args)
        self.assertFalse((self.output / "resume").exists())
        self.assertTrue((self.output / "comparison.json").is_file())

    def test_a_fresh_journaled_run_allows_an_existing_empty_output(self) -> None:
        self.output.mkdir()
        run_with_fakes(namespace(self.output, self.adapter, save_every=4))
        self.assertTrue((self.output / "comparison.json").is_file())

    def test_a_journaling_run_refuses_results_without_a_journal(self) -> None:
        self.output.mkdir()
        (self.output / "base.predictions.jsonl").write_text("{}\n", encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "never overwrites raw predictions"):
            run_with_fakes(namespace(self.output, self.adapter, save_every=4))

    def test_resume_refuses_to_overwrite_a_changed_final_prediction(self) -> None:
        run_with_fakes(namespace(self.output, self.adapter, save_every=4))
        final = self.output / "base.predictions.jsonl"
        final.write_text(final.read_text(encoding="utf-8").replace("INSUFFICIENT", "tampered", 1), encoding="utf-8")
        with self.assertRaisesRegex(journal.JournalError, "refusing to overwrite"):
            run_with_fakes(namespace(self.output, self.adapter, resume=True))

    def test_resume_refuses_a_changed_decoding_parameter(self) -> None:
        run_with_fakes(namespace(self.output, self.adapter, save_every=4))
        changed = namespace(self.output, self.adapter, resume=True)
        changed.max_new_tokens = 32
        with self.assertRaisesRegex(journal.JournalError, "decode.max_new_tokens"):
            run_with_fakes(changed)

    def test_resume_refuses_a_changed_adapter(self) -> None:
        run_with_fakes(namespace(self.output, self.adapter, save_every=4))
        (self.adapter / "adapter_model.safetensors").write_bytes(b"different-weights")
        with self.assertRaisesRegex(journal.JournalError, "adapter_model.safetensors"):
            run_with_fakes(namespace(self.output, self.adapter, resume=True))

    def test_a_truncated_batch_stops_before_the_model_loads(self) -> None:
        fake_generate.state["fail_on"] = fake_encode(None, self.rows[2]["messages"], 0)["tag"]
        with self.assertRaises(RuntimeError):
            run_with_fakes(namespace(self.output, self.adapter))
        batch = self.output / "resume" / "adapter" / "batch-000000-000002.jsonl"
        batch.write_text(batch.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
        fake_generate.state = {"fail_on": None, "calls": []}
        with self.assertRaisesRegex(journal.JournalError, "truncated or corrupt"):
            run_with_fakes(namespace(self.output, self.adapter, resume=True))


class ResumeCliTests(unittest.TestCase):
    """The CPU-only plan path validates a journal before a GPU is spent."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        self.rows = make_rows(self.root / "data")
        self.adapter = make_adapter(self.root)
        self.output = self.root / "eval"
        self.settings = evaluate.shared_settings(namespace(self.output, self.adapter))
        identity = evaluate.evaluation_identity(
            self.settings,
            self.rows,
            self.adapter,
            "pinned-template",
            use_cache=True,
        )
        pending = journal.EvaluationJournal(self.output / "resume")
        pending.open(identity, resume=False)
        self.predictions = [
            {
                "id": row["id"],
                "response": "CITE: NONE\nANSWER: INSUFFICIENT",
                "prompt_sha256": f"prompt:{row['id']}",
                "prompt_tokens": 3,
                "arm": "base",
            }
            for row in self.rows[:2]
        ]
        pending.write_batch("base", 0, self.predictions)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def plan(self, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "evaluate.py"),
                "--plan",
                "--resume",
                "--adapter",
                str(self.adapter),
                "--output",
                str(self.output),
                "--data",
                str(self.root / "data"),
                "--split",
                "test",
                "--limit",
                "4",
                "--no-thinking",
                *extra,
            ],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
        )

    def test_plan_reports_the_next_row(self) -> None:
        result = self.plan()
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertTrue(plan["journal"]["resumable"])
        self.assertEqual(plan["journal"]["arms"]["base"]["next_row"], 2)
        self.assertEqual(plan["journal"]["arms"]["adapter"]["next_row"], 0)

    def test_plan_refuses_a_changed_parameter(self) -> None:
        result = self.plan("--max-new-tokens", "32")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("decode.max_new_tokens", result.stderr)

    def test_plan_refuses_a_truncated_batch(self) -> None:
        batch = self.output / "resume" / "base" / "batch-000000-000002.jsonl"
        batch.write_text(batch.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
        result = self.plan()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("truncated or corrupt", result.stderr)

    def test_plan_refuses_a_missing_journal(self) -> None:
        output = self.root / "other"
        result = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_DIR / "evaluate.py"),
                "--plan",
                "--resume",
                "--adapter",
                str(self.adapter),
                "--output",
                str(output),
                "--data",
                str(self.root / "data"),
                "--split",
                "test",
                "--limit",
                "4",
                "--no-thinking",
            ],
            cwd=SCRIPT_DIR,
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no resume journal", result.stderr)


if __name__ == "__main__":
    unittest.main()
