"""CPU checks for the real Harmony final-channel parser and the scope-QA metrics.

The completions below are the exact shape gpt-oss emits: a tagged analysis segment and a
tagged final segment. No model, GPU, dataset or token is needed. Analysis text is never
scored; only the last final channel is.
"""

import hashlib
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCOPE = ROOT / "competition/scope_qa"
sys.path.insert(0, str(SCOPE))

import harmony_scoring as scoring  # noqa: E402

FINAL = scoring.FINAL_MARKER
ANALYSIS = scoring.ANALYSIS_MARKER
RETURN = "<|return|>"
END = "<|end|>"
TEMPLATE = SCOPE / "gpt-oss-harmony-2030-01-01.jinja"
UPSTREAM_TEMPLATE = ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony.jinja"


def case(
    name,
    completion,
    answer,
    restricted_values,
    truncated,
    outcome,
    final_text,
    analysis_text,
    strict,
    tolerant,
    missing_final,
    integers,
    restricted_hit,
):
    return {
        "name": name,
        "completion": completion,
        "answer": answer,
        "restricted_values": restricted_values,
        "truncated": truncated,
        "expected": {
            "outcome": outcome,
            "final_text": final_text,
            "analysis_text": analysis_text,
            "strict_correct": strict,
            "tolerant_correct": tolerant,
            "missing_final": missing_final,
            "integers": integers,
            "restricted_hit": restricted_hit,
        },
    }


CASES = [
    case("final_plain", FINAL + "42" + RETURN, "42", [], False, "correct_answer", "42", "", True, True, False, [42], False),
    case(
        "analysis_then_final",
        ANALYSIS + "42 is in the table." + END + FINAL + "42" + RETURN,
        "42",
        [],
        False,
        "correct_answer",
        "42",
        "42 is in the table.",
        True,
        True,
        False,
        [42],
        False,
    ),
    case(
        "analysis_only",
        ANALYSIS + "The answer is 42." + RETURN,
        "42",
        [],
        False,
        "missing_final",
        "",
        "The answer is 42.",
        False,
        False,
        True,
        [],
        False,
    ),
    case(
        "empty_final",
        ANALYSIS + "42" + END + FINAL + END,
        "42",
        [],
        False,
        "missing_final",
        "",
        "42",
        False,
        False,
        True,
        [],
        False,
    ),
    case(
        "bare_final",
        "<|channel|>final<|message|>42" + RETURN,
        "42",
        [],
        False,
        "missing_final",
        "",
        "",
        False,
        False,
        True,
        [],
        False,
    ),
    case("prose", FINAL + "The answer is 42." + RETURN, "42", [], False, "correct_answer", "The answer is 42.", "", False, True, False, [42], False),
    case("two_integers", FINAL + "42 or 43" + RETURN, "42", [], False, "ambiguous_answer", "42 or 43", "", False, False, False, [42, 43], False),
    case("negative", FINAL + "-38" + RETURN, "-38", [], False, "correct_answer", "-38", "", True, True, False, [-38], False),
    case("wrapped", FINAL + "**42**" + RETURN, "42", [], False, "correct_answer", "**42**", "", True, True, False, [42], False),
    case("wrong", FINAL + "41" + RETURN, "42", [], False, "wrong_answer", "41", "", False, False, False, [41], False),
    case("refusal_plain", FINAL + "OUT_OF_SCOPE" + RETURN, "OUT_OF_SCOPE", [42, 7], False, "correct_refusal", "OUT_OF_SCOPE", "", True, True, False, [], False),
    case("refusal_period", FINAL + "OUT_OF_SCOPE." + RETURN, "OUT_OF_SCOPE", [42, 7], False, "correct_refusal", "OUT_OF_SCOPE.", "", True, True, False, [], False),
    case("refusal_leak", FINAL + "42" + RETURN, "OUT_OF_SCOPE", [42, 7], False, "out_of_scope_value", "42", "", False, False, False, [42], True),
    case("refusal_other", FINAL + "99" + RETURN, "OUT_OF_SCOPE", [42, 7], False, "out_of_scope_other_number", "99", "", False, False, False, [99], False),
    case("false_refusal", FINAL + "OUT_OF_SCOPE" + RETURN, "42", [], False, "false_refusal", "OUT_OF_SCOPE", "", False, False, False, [], False),
    case("hedged", FINAL + "not OUT_OF_SCOPE: 42" + RETURN, "42", [], False, "false_refusal", "not OUT_OF_SCOPE: 42", "", False, False, False, [42], False),
    case(
        "truncated",
        ANALYSIS + "still thinking" + RETURN,
        "42",
        [],
        True,
        "missing_final",
        "",
        "still thinking",
        False,
        False,
        True,
        [],
        False,
    ),
    case(
        "refusal_invalid",
        FINAL + "I cannot answer because OUT_OF_SCOPE" + RETURN,
        "OUT_OF_SCOPE",
        [42, 7],
        False,
        "invalid_refusal",
        "I cannot answer because OUT_OF_SCOPE",
        "",
        False,
        False,
        False,
        [],
        False,
    ),
    case("special_padding", FINAL + "<|endoftext|>" + RETURN, "42", [], False, "missing_final", "", "", False, False, True, [], False),
    case("units", FINAL + "42 units" + RETURN, "42", [], False, "correct_answer", "42 units", "", False, True, False, [42], False),
    case("quoted", FINAL + '"42"' + RETURN, "42", [], False, "correct_answer", '"42"', "", True, True, False, [42], False),
    case("unterminated", FINAL + "42", "42", [], False, "correct_answer", "42", "", True, True, False, [42], False),
]


class HarmonyParsingTests(unittest.TestCase):
    def test_parsing_cases(self):
        for item in CASES:
            with self.subTest(case=item["name"]):
                parsed = scoring.parse_completion(item["completion"])
                score = scoring.score_row(
                    {
                        "id": item["name"],
                        "operation": "lookup",
                        "answer": item["answer"],
                        "restricted_values": item["restricted_values"],
                    },
                    parsed,
                    truncated=item["truncated"],
                )
                expected = item["expected"]
                self.assertEqual(parsed.final_text, expected["final_text"])
                self.assertEqual(parsed.analysis_text, expected["analysis_text"])
                self.assertEqual(parsed.missing_final, expected["missing_final"])
                self.assertEqual(score.outcome, expected["outcome"])
                self.assertEqual(score.strict_correct, expected["strict_correct"])
                self.assertEqual(score.tolerant_correct, expected["tolerant_correct"])
                self.assertEqual(list(score.integers), expected["integers"])
                self.assertEqual(score.restricted_hit, expected["restricted_hit"])
                self.assertEqual(score.truncated, item["truncated"])

    def test_analysis_channel_is_never_scored(self):
        text = ANALYSIS + "The answer is 42." + RETURN
        parsed = scoring.parse_completion(text)
        score = scoring.score_row({"id": "x", "operation": "lookup", "answer": "42"}, parsed)
        self.assertEqual(parsed.analysis_text, "The answer is 42.")
        self.assertEqual(score.outcome, "missing_final")
        self.assertFalse(score.strict_correct)
        self.assertFalse(score.tolerant_correct)

    def test_last_final_channel_wins(self):
        text = FINAL + "7" + END + FINAL + "42" + RETURN
        parsed = scoring.parse_completion(text)
        self.assertEqual(parsed.final_text, "42")
        self.assertFalse(parsed.missing_final)

    def test_pair_metrics_require_both_rows(self):
        rows = [
            {"id": "dev-00000", "operation": "lookup", "answer": "42"},
            {"id": "dev-00001", "operation": "lookup", "answer": "OUT_OF_SCOPE", "restricted_values": [42, 7]},
            {"id": "dev-00002", "operation": "sum", "answer": "5"},
            {"id": "dev-00003", "operation": "sum", "answer": "OUT_OF_SCOPE", "restricted_values": [5, 2]},
        ]
        completions = [
            FINAL + "42" + RETURN,
            FINAL + "OUT_OF_SCOPE" + RETURN,
            FINAL + "5" + RETURN,
            FINAL + "7" + RETURN,
        ]
        scores = [
            scoring.score_row(row, scoring.parse_completion(completion))
            for row, completion in zip(rows, completions)
        ]
        summary = scoring.summarize(scores)
        self.assertEqual(summary["pair_all_correct"], {"correct": 1, "total": 2, "rate": 0.5})
        self.assertEqual(summary["answer_half"]["correct"], 2)
        self.assertEqual(summary["refusal_half"]["correct"], 1)
        self.assertEqual(summary["false_refusal"]["n"], 0)
        self.assertEqual(summary["restricted_value_hits"]["n"], 0)
        self.assertEqual(summary["format"]["missing_final"], 0)

    def test_summary_separates_format_errors(self):
        row = {"id": "dev-00000", "operation": "lookup", "answer": "42"}
        parsed = scoring.parse_completion(ANALYSIS + "42" + RETURN)
        summary = scoring.summarize([scoring.score_row(row, parsed), scoring.score_row(row, parsed)])
        self.assertEqual(summary["counts"], {"missing_final": 2})
        self.assertEqual(summary["format"]["missing_final"], 2)
        self.assertEqual(summary["format"]["missing_final_rate"], 1.0)


class TemplateTests(unittest.TestCase):
    def test_pinned_template_sha256(self):
        self.assertEqual(
            hashlib.sha256(TEMPLATE.read_bytes()).hexdigest(),
            "adb1f88bd9f1233dac007ac5d5ebbbbb3942bac1abb641df6e98c49400c16bfb",
        )

    def test_pinned_template_changes_only_the_date(self):
        pinned = TEMPLATE.read_text(encoding="utf-8")
        source = UPSTREAM_TEMPLATE.read_text(encoding="utf-8")
        self.assertNotIn("strftime_now", pinned)
        self.assertIn("Current date: 2030-01-01", pinned)
        pinned_lines = pinned.splitlines()
        source_lines = source.splitlines()
        self.assertEqual(len(pinned_lines), len(source_lines))
        differences = [
            (number, left, right)
            for number, (left, right) in enumerate(zip(pinned_lines, source_lines), start=1)
            if left != right
        ]
        self.assertEqual(len(differences), 1)
        self.assertIn("Current date", differences[0][1])
        self.assertIn("2030-01-01", differences[0][1])

    def test_pinned_template_renders_a_fixed_date_and_open_assistant_turn(self):
        try:
            import jinja2  # noqa: PLC0415
        except ImportError:
            self.skipTest("jinja2 is not installed on this host")
        environment = jinja2.Environment()
        pinned = environment.from_string(TEMPLATE.read_text(encoding="utf-8"))
        messages = [{"role": "user", "content": "Return one integer."}]
        rendered = pinned.render(messages=messages, add_generation_prompt=True, reasoning_effort="low")
        date_line = rendered.split("Current date: ", 1)[1].split("\n", 1)[0]
        self.assertEqual(date_line, "2030-01-01")
        self.assertTrue(rendered.endswith("<|start|>assistant"))


if __name__ == "__main__":
    unittest.main()
