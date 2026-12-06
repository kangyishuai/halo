"""CPU fixtures and invariants for the Glimmer archive artifact.

Run with Python 3.12 from the repository root:

    python competition/glimmer_archive/test_glimmer_archive.py -v

No GPU, model, network or token is needed. The full-corpus audit and the CLI ``--check`` each take about
two seconds.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import audit
import corpus
import diagnose
import generate
import protocol
import score

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("GLIMMER_DATA_DIR", HERE / "data"))
FIXTURES = DATA / "fixtures"
SPLITS = ("train", "dev", "test")


def _load_split(split: str) -> list[dict]:
    """Load one generated split."""
    return score.load_jsonl(DATA / f"{split}.jsonl")


def _fixture(name: str) -> dict[str, str]:
    """Load one fixture as an id-to-completion map."""
    return score.load_predictions(FIXTURES / f"{name}.jsonl")


class CorpusTests(unittest.TestCase):
    """Generator determinism and split structure."""

    def test_generator_is_deterministic(self) -> None:
        first = {split: corpus.build_rows(split, 20, seed=corpus.SPLIT_SEEDS[split]) for split in SPLITS}
        second = {split: corpus.build_rows(split, 20, seed=corpus.SPLIT_SEEDS[split]) for split in SPLITS}
        for split in SPLITS:
            self.assertEqual(generate.render_jsonl(first[split]), generate.render_jsonl(second[split]))

    def test_small_corpus_audits(self) -> None:
        rows = {split: corpus.build_rows(split, 20, seed=corpus.SPLIT_SEEDS[split]) for split in SPLITS}
        report = audit.audit_corpus(rows)
        self.assertTrue(report["ok"], report["errors"] + report["pair_errors"])

    def test_full_corpus_audits(self) -> None:
        rows = {split: _load_split(split) for split in SPLITS}
        report = audit.audit_corpus(rows)
        self.assertTrue(report["ok"], report["errors"] + report["pair_errors"])
        self.assertEqual(report["splits"]["train"]["rows"], 480)
        self.assertEqual(report["splits"]["dev"]["rows"], 96)
        self.assertEqual(report["splits"]["test"]["rows"], 192)

    def test_pair_edit_metadata(self) -> None:
        expected = {
            "support_removed": "remove_support",
            "detail_added": "add_detail",
            "conflict_added": "add_conflict",
            "value_shift": "shift_value",
            "citation_shift": "drop_support",
        }
        rows = _load_split("test")
        seen = set()
        for row in rows:
            if row["id"].endswith("-b") and row["pair_kind"] not in seen:
                seen.add(row["pair_kind"])
                self.assertEqual(row["edit"]["kind"], expected[row["pair_kind"]])
        self.assertEqual(seen, set(expected))

    def test_generated_files_match(self) -> None:
        result = subprocess.run(
            [sys.executable, str(HERE / "generate.py"), "--out-dir", str(DATA), "--check"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr + result.stdout)


class ContractTests(unittest.TestCase):
    """The public contract agrees with the files it describes."""

    def test_contract_hashes(self) -> None:
        contract = json.loads((DATA / "contract.json").read_text(encoding="utf-8"))
        for split in SPLITS:
            rendered = (DATA / f"{split}.jsonl").read_bytes()
            self.assertEqual(hashlib.sha256(rendered).hexdigest(), contract["splits"][split]["sha256"])
        for name, digest in contract["fixtures"].items():
            rendered = (FIXTURES / f"{name}.jsonl").read_bytes()
            self.assertEqual(hashlib.sha256(rendered).hexdigest(), digest)
        self.assertEqual(hashlib.sha256((DATA / "audit.json").read_bytes()).hexdigest(), contract["audit"]["sha256"])
        self.assertEqual(
            hashlib.sha256((DATA / "baselines.json").read_bytes()).hexdigest(),
            contract["baselines"]["sha256"],
        )
        self.assertEqual(protocol.template_sha256(), contract["template"]["sha256"])

    def test_contract_counts(self) -> None:
        contract = json.loads((DATA / "contract.json").read_text(encoding="utf-8"))
        self.assertEqual(contract["model"]["hub_id"], protocol.MODEL)
        self.assertEqual(contract["model"]["revision"], protocol.REVISION)
        self.assertEqual(contract["sft"]["assistant_message_template"], "<|start|>assistant")
        self.assertTrue(contract["sft"]["train_on_completions_only"])
        self.assertTrue(contract["sft"]["force_chat_template"])
        self.assertEqual(contract["splits"]["test"]["answerable"], 134)
        self.assertEqual(contract["splits"]["test"]["insufficient"], 58)


class ParserTests(unittest.TestCase):
    """The completion splitter keeps reasoning out of the scored answer."""

    def test_segments_are_separate(self) -> None:
        completion = (
            " to=self<|message|>The entry says 12.<|eom|>"
            "<|start|>assistant to=user<|message|>CITE: R-001\nANSWER: 12<|eot|>"
        )
        parsed = protocol.parse_completion(completion)
        self.assertEqual(parsed["thinking"], "The entry says 12.")
        self.assertEqual(parsed["final"], "CITE: R-001\nANSWER: 12")
        self.assertFalse(parsed["missing_final"])
        self.assertEqual(protocol.parse_response(completion)["answer"], 12)

    def test_final_without_marker(self) -> None:
        completion = " to=user<|message|>CITE: R-001\nANSWER: 12<|eot|>"
        self.assertEqual(protocol.parse_response(completion)["answer"], 12)

    def test_reasoning_answer_is_not_scored(self) -> None:
        completion = " to=self<|message|>CITE: R-001\nANSWER: 12<|eom|><|start|>assistant to=user<|message|><|eot|>"
        parsed = protocol.parse_completion(completion)
        self.assertTrue(parsed["missing_final"])
        self.assertIsNotNone(protocol.parse_response(completion)["error"])

    def test_refusal(self) -> None:
        parsed = protocol.parse_response(" to=user<|message|>CITE: NONE\nANSWER: INSUFFICIENT<|eot|>")
        self.assertTrue(parsed["refusal"])
        self.assertEqual(parsed["citations"], ())
        self.assertIsNone(parsed["error"])

    def test_invalid_refusal_keeps_citations(self) -> None:
        parsed = protocol.parse_response(" to=user<|message|>CITE: R-001\nANSWER: INSUFFICIENT<|eot|>")
        self.assertTrue(parsed["refusal"])
        self.assertEqual(parsed["citations"], ("R-001",))

    def test_two_lines_required(self) -> None:
        parsed = protocol.parse_response(" to=user<|message|>The answer is 12.<|eot|>")
        self.assertIsNotNone(parsed["error"])

    def test_extra_line_rejected(self) -> None:
        parsed = protocol.parse_response(" to=user<|message|>CITE: R-001\nANSWER: 12\nextra<|eot|>")
        self.assertIsNotNone(parsed["error"])

    def test_date_answer(self) -> None:
        parsed = protocol.parse_response(" to=user<|message|>CITE: D-001\nANSWER: 2031-04-09<|eot|>")
        self.assertEqual(parsed["answer"], "2031-04-09")

    def test_citations_are_sets(self) -> None:
        parsed = protocol.parse_response(" to=user<|message|>CITE: R-002, R-001\nANSWER: 12<|eot|>")
        self.assertEqual(parsed["citations"], ("R-001", "R-002"))


class ScorerTests(unittest.TestCase):
    """The scorer, its outcomes and the fixed fixtures."""

    def test_fixture_metrics(self) -> None:
        rows = _load_split("test")
        metrics = {name: score.summarize(rows, _fixture(name))["metrics"] for name in generate.FIXTURE_NAMES}
        self.assertEqual(metrics["oracle"]["joint_exact"], 1.0)
        self.assertEqual(metrics["oracle"]["balanced_joint"], 1.0)
        self.assertEqual(metrics["oracle"]["answerability_mcc"], 1.0)
        self.assertAlmostEqual(metrics["always_insufficient"]["joint_exact"], 58 / 192, places=6)
        self.assertEqual(metrics["always_insufficient"]["balanced_joint"], 0.5)
        self.assertEqual(metrics["always_insufficient"]["answerability_mcc"], 0.0)
        self.assertFalse(metrics["always_insufficient"]["valid"])
        self.assertEqual(metrics["cite_all_zero"]["joint_exact"], 0.0)
        self.assertEqual(metrics["first_document_zero"]["joint_exact"], 0.0)
        self.assertEqual(metrics["malformed"]["format_error_rate"], 1.0)
        self.assertEqual(metrics["thinking_only"]["missing_final_rate"], 1.0)
        self.assertEqual(metrics["thinking_only"]["joint_exact"], 0.0)
        self.assertEqual(metrics["final_without_marker"]["joint_exact"], 1.0)

    def test_fixed_baselines(self) -> None:
        rows = _load_split("test")
        baselines = score.baselines(rows)
        self.assertEqual(baselines["oracle"]["joint_exact"], 1.0)
        self.assertFalse(baselines["always_insufficient"]["valid"])
        self.assertLess(baselines["always_insufficient"]["joint_exact"], 0.55)
        self.assertEqual(baselines["cite_all_zero"]["joint_exact"], 0.0)

    def test_unknown_citation(self) -> None:
        rows = _load_split("test")
        row = next(row for row in rows if row["label"]["status"] == "answerable")
        completion = f" to=user<|message|>CITE: Z-999\nANSWER: {row['label']['answer']}<|eot|>"
        result = score.classify(row, protocol.parse_response(completion))
        self.assertEqual(result["outcome"], "unknown_citation")

    def test_invalid_refusal_outcome(self) -> None:
        rows = _load_split("test")
        row = next(row for row in rows if row["label"]["status"] == "insufficient")
        completion = " to=user<|message|>CITE: D-001\nANSWER: INSUFFICIENT<|eot|>"
        result = score.classify(row, protocol.parse_response(completion))
        self.assertEqual(result["outcome"], "invalid_refusal")

    def test_coverage_mismatch(self) -> None:
        rows = _load_split("test")
        with self.assertRaises(ValueError):
            score.summarize(rows, {rows[0]["id"]: "CITE: NONE\nANSWER: INSUFFICIENT"})

    def test_compare_files_reads_matching_sidecars(self) -> None:
        metadata = {
            "model": protocol.MODEL,
            "revision": protocol.REVISION,
            "template_sha256": protocol.template_sha256(),
            "data_sha256": hashlib.sha256((DATA / "test.jsonl").read_bytes()).hexdigest(),
            "reasoning_effort": "high",
            "decode": {"max_new_tokens": 512, "do_sample": False},
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, fixture in (("base", "oracle"), ("adapter", "final_without_marker")):
                predictions = root / f"{name}.jsonl"
                predictions.write_bytes((FIXTURES / f"{fixture}.jsonl").read_bytes())
                sidecar = root / f"{name}.jsonl.summary.json"
                sidecar.write_text(
                    json.dumps({"metadata": {**metadata, "adapter": None if name == "base" else "x"}}),
                    encoding="utf-8",
                )
            report = score.compare_files(root / "base.jsonl", root / "adapter.jsonl", DATA / "test.jsonl", 1, 100)
            self.assertEqual(report["delta"], 0.0)
            self.assertEqual(report["mcnemar"]["p_value"], 1.0)

    def test_mcnemar_and_bootstrap(self) -> None:
        base = [{"id": f"r{index}", "joint_correct": False} for index in range(10)]
        adapter = [{"id": f"r{index}", "joint_correct": True} for index in range(10)]
        report = score.compare(base, adapter, seed=1, iterations=200)
        self.assertEqual(report["mcnemar"]["adapter_only"], 10)
        self.assertLess(report["mcnemar"]["p_value"], 0.01)
        self.assertEqual(report["bootstrap"]["delta"], 1.0)
        same = score.compare(base, copy.deepcopy(base), seed=1, iterations=50)
        self.assertEqual(same["mcnemar"]["p_value"], 1.0)
        self.assertEqual(same["bootstrap"]["delta"], 0.0)


class DiagnosticTests(unittest.TestCase):
    """The same-completion diagnostic widens the reader without changing the model's words."""

    def _classify(self, completion: str) -> str:
        row = _load_split("test")[0]
        return diagnose.classify_completion(row, completion)["class"]

    def test_oracle_passes_every_reader(self) -> None:
        rows = _load_split("test")
        report = diagnose.diagnose(rows, _fixture("oracle"))
        self.assertEqual(report["readers"]["strict"]["correct"], 192)
        self.assertEqual(report["readers"]["same_completion"]["correct"], 192)
        self.assertEqual(report["taxonomy"], {"correct": 192})

    def test_malformed_has_no_block(self) -> None:
        rows = _load_split("test")
        report = diagnose.diagnose(rows, _fixture("malformed"))
        self.assertEqual(report["readers"]["same_completion"]["correct"], 0)
        self.assertEqual(report["taxonomy"], {"no_block": 192})

    def test_thinking_only_is_reasoning_rescue(self) -> None:
        rows = _load_split("test")
        report = diagnose.diagnose(rows, _fixture("thinking_only"))
        self.assertEqual(report["readers"]["strict"]["correct"], 0)
        self.assertEqual(report["readers"]["final_block"]["correct"], 0)
        self.assertEqual(report["readers"]["same_completion"]["correct"], 192)
        self.assertEqual(report["taxonomy"], {"format_only_reasoning": 192})

    def test_summary_before_block_is_format_only(self) -> None:
        row = next(row for row in _load_split("test") if row["label"]["status"] == "answerable")
        target = protocol.format_target(row["label"])
        completion = f" to=user<|message|>Evidence summary.\n\n{target}<|eot|>"
        self.assertEqual(diagnose.classify_completion(row, completion)["class"], "format_only_final")

    def test_truncated_block_is_not_a_value_error(self) -> None:
        parse = " to=self<|message|>CITE: D-001\nANSWER:<|eom|><|start|>assistant to=user<|message|><|eot|>"
        self.assertEqual(self._classify(parse), "truncated_block")

    def test_missing_final_segment(self) -> None:
        parse = " to=self<|message|>prose<|eom|><|start|>assistant to=user<|message|><|eot|>"
        self.assertEqual(self._classify(parse), "missing_final")

    def test_wrong_value(self) -> None:
        row = next(row for row in _load_split("test") if row["label"]["status"] == "answerable")
        citations = ", ".join(row["label"]["citations"])
        answer = row["label"]["answer"] + 1
        completion = f" to=user<|message|>CITE: {citations}\nANSWER: {answer}<|eot|>"
        self.assertEqual(diagnose.classify_completion(row, completion)["class"], "value_error")

    def test_wrong_citation(self) -> None:
        row = next(row for row in _load_split("test") if row["label"]["status"] == "answerable")
        completion = f" to=user<|message|>CITE: Z-999\nANSWER: {row['label']['answer']}<|eot|>"
        self.assertEqual(diagnose.classify_completion(row, completion)["class"], "citation_error")

    def test_conflict_answered_is_a_refusal_error(self) -> None:
        row = next(row for row in _load_split("test") if row["label"]["reason"] == "conflict")
        completion = f" to=user<|message|>CITE: {row['documents'][0]['id']}\nANSWER: 1<|eot|>"
        self.assertEqual(diagnose.classify_completion(row, completion)["class"], "refusal_error")

    def test_invalid_refusal_is_a_citation_error(self) -> None:
        row = next(row for row in _load_split("test") if row["label"]["reason"] == "absent_record")
        completion = f" to=user<|message|>CITE: {row['documents'][0]['id']}\nANSWER: INSUFFICIENT<|eot|>"
        self.assertEqual(diagnose.classify_completion(row, completion)["class"], "citation_error")

    def test_taxonomy_covers_every_row(self) -> None:
        rows = _load_split("test")
        report = diagnose.diagnose(rows, _fixture("always_insufficient"))
        self.assertEqual(sum(report["taxonomy"].values()), 192)
        self.assertEqual(report["taxonomy"], {"correct": 58, "refusal_error": 134})

    def test_coverage_mismatch(self) -> None:
        rows = _load_split("test")
        with self.assertRaises(ValueError):
            diagnose.diagnose(rows, {rows[0]["id"]: "CITE: NONE\nANSWER: INSUFFICIENT"})


class AuditTests(unittest.TestCase):
    """The audit rejects a mutated row, pair or contract, so it can fail when behaviour breaks."""

    def test_label_mutation_is_caught(self) -> None:
        row = copy.deepcopy(_load_split("test")[0])
        row["label"]["answer"] = "wrong"
        self.assertTrue(audit.audit_row(row, "test"))

    def test_body_mutation_is_caught(self) -> None:
        row = copy.deepcopy(_load_split("test")[0])
        row["documents"][0]["body"] = "A body that is not in the prompt."
        self.assertTrue(audit.audit_row(row, "test"))

    def test_pair_mutation_is_caught(self) -> None:
        rows = _load_split("test")
        pair = [copy.deepcopy(row) for row in rows if row["pair_id"] == rows[0]["pair_id"]]
        pair[1]["label"]["status"] = "answerable"
        self.assertTrue(audit.audit_pair(pair, "test"))

    def test_isolation(self) -> None:
        rows = {split: _load_split(split) for split in SPLITS}
        report = audit.audit_corpus(rows)
        self.assertTrue(report["ok"])
        for values in report["cross_split"]["noun_overlap"].values():
            self.assertEqual(values, [])


class TemplateAndRecipeTests(unittest.TestCase):
    """The pinned template and the supported LoRA recipe are present and wired to the mask."""

    def test_template_contract(self) -> None:
        template = (protocol.REPO_ROOT / protocol.TEMPLATE_PATH).read_text(encoding="utf-8")
        for token in ("reasoning_content", "to=self", "recipient", "'user'", "<|eom|>", "<|eot|>", "reasoning_effort"):
            self.assertIn(token, template)
        self.assertEqual(
            protocol.template_sha256(),
            "d3b1ddb2ded615b720b6d853099747af76e6a141a5f5797856b905bb0e51bc56",
        )

    def test_recipe_contract(self) -> None:
        recipe = (HERE / "sft-glimmer-archive-60.yaml").read_text(encoding="utf-8")
        for line in (
            "chat_template: jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja",
            "force_chat_template: true",
            'assistant_message_template: "<|start|>assistant"',
            "train_on_completions_only: true",
            "model_revision: 1297fd7dfeac4598948a5d15886968435c81c2b7",
            "max_steps: 60",
            "gradient_accumulation_steps: 8",
            "lora_r: 64",
            "lora_alpha: 128",
        ):
            self.assertIn(line, recipe)

    def test_rows_separate_reasoning_from_answer(self) -> None:
        for row in _load_split("test"):
            assistant = row["messages"][-1]
            self.assertTrue(assistant["reasoning_content"])
            self.assertTrue(assistant["content"].startswith("CITE: "))
            self.assertNotIn("CITE:", assistant["reasoning_content"])
            self.assertNotIn("ANSWER:", assistant["reasoning_content"])


if __name__ == "__main__":
    unittest.main()
