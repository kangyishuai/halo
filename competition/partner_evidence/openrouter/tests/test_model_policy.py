from __future__ import annotations

from decimal import Decimal
import json
import unittest

from grading.model_policy import (
    Candidate,
    ModelPolicyError,
    admit,
    audit_negative_examples,
    load_models,
    parse_models_document,
    select,
    selection_to_dict,
)
from tests.helpers import PACKAGE_ROOT

SNAPSHOT = "a" * 64


def policy_document() -> dict:
    return {
        "policy_version": "test-policy-1",
        "catalog_snapshot_sha256": SNAPSHOT,
        "catalog_snapshot_note": "test",
        "min_context_window": 8192,
        "max_output_tokens": 500,
        "allow_stub_models": True,
        "denied_aliases": ["gpt-4", "openai/gpt-4"],
        "denied_suffixes": [":free", ":nitro"],
        "require_price": True,
        "decision": "test",
        "decision_reason": "test",
        "candidates": [],
    }


def verified_candidate(model_id: str = "example/model-a", **overrides) -> Candidate:
    values = {
        "model_id": model_id,
        "role": "judge",
        "catalog_verified": True,
        "catalog_snapshot_sha256": SNAPSHOT,
        "context_window": 32768,
        "supports_json_mode": True,
        "input_usd_per_mtok": Decimal("0.10"),
        "output_usd_per_mtok": Decimal("0.40"),
    }
    values.update(overrides)
    return Candidate(**values)


def policy():
    parsed, _ = parse_models_document(policy_document())
    return parsed


class AdmissionTests(unittest.TestCase):
    def test_valid_live_candidate_is_admitted(self):
        admission = admit(verified_candidate(), policy(), "live")
        self.assertTrue(admission.approved)
        self.assertEqual(admission.reasons, ())

    def test_auto_router_is_rejected(self):
        admission = admit(verified_candidate("openrouter/auto"), policy(), "live")
        self.assertFalse(admission.approved)
        self.assertIn("AUTO_ROUTER", admission.reasons)

    def test_free_tier_is_rejected(self):
        admission = admit(verified_candidate("example/model-a:free"), policy(), "live")
        self.assertIn("FREE_TIER", admission.reasons)

    def test_router_selector_is_rejected(self):
        admission = admit(verified_candidate("~example/model-a"), policy(), "live")
        self.assertIn("ROUTER_SELECTOR", admission.reasons)

    def test_uppercase_is_rejected(self):
        admission = admit(verified_candidate("Example/Model-A"), policy(), "live")
        self.assertIn("MALFORMED_ID", admission.reasons)

    def test_missing_provider_is_rejected(self):
        admission = admit(verified_candidate("model-a"), policy(), "live")
        self.assertIn("MALFORMED_ID", admission.reasons)

    def test_unreviewed_variant_is_rejected(self):
        admission = admit(verified_candidate("example/model-a:reviewed"), policy(), "live")
        self.assertIn("ROUTING_VARIANT_UNREVIEWED", admission.reasons)

    def test_reviewed_variant_can_pass(self):
        admission = admit(
            verified_candidate("example/model-a:reviewed", approved_variant=True),
            policy(),
            "live",
        )
        self.assertTrue(admission.approved)

    def test_unverified_catalog_is_rejected(self):
        admission = admit(
            verified_candidate("example/model-a", catalog_verified=False), policy(), "live"
        )
        self.assertIn("CATALOG_UNVERIFIED", admission.reasons)

    def test_snapshot_mismatch_is_rejected(self):
        admission = admit(
            verified_candidate(
                "example/model-a", catalog_snapshot_sha256="b" * 64
            ),
            policy(),
            "live",
        )
        self.assertIn("CATALOG_SNAPSHOT_MISMATCH", admission.reasons)

    def test_small_context_is_rejected(self):
        admission = admit(
            verified_candidate("example/model-a", context_window=1024), policy(), "live"
        )
        self.assertIn("CONTEXT_TOO_SMALL", admission.reasons)

    def test_unknown_context_is_rejected(self):
        admission = admit(
            verified_candidate("example/model-a", context_window=None), policy(), "live"
        )
        self.assertIn("CONTEXT_UNVERIFIED", admission.reasons)
        self.assertNotIn("CONTEXT_TOO_SMALL", admission.reasons)

    def test_missing_json_mode_is_rejected(self):
        admission = admit(
            verified_candidate("example/model-a", supports_json_mode=None), policy(), "live"
        )
        self.assertIn("JSON_MODE_UNVERIFIED", admission.reasons)

    def test_missing_price_is_rejected(self):
        admission = admit(
            verified_candidate("example/model-a", input_usd_per_mtok=None), policy(), "live"
        )
        self.assertIn("PRICE_UNVERIFIED", admission.reasons)

    def test_stub_is_rejected_in_live_mode(self):
        admission = admit(
            Candidate(
                model_id="stub/local-judge-a",
                role="judge",
                stub_only=True,
                catalog_verified=False,
            ),
            policy(),
            "live",
        )
        self.assertIn("STUB_MODEL_IN_LIVE", admission.reasons)

    def test_stub_is_admitted_in_stub_mode(self):
        admission = admit(
            Candidate(
                model_id="stub/local-judge-a",
                role="judge",
                stub_only=True,
                catalog_verified=False,
            ),
            policy(),
            "stub",
        )
        self.assertTrue(admission.approved)


class SelectionTests(unittest.TestCase):
    def test_selection_keeps_rejected_candidates(self):
        document = policy_document()
        document["candidates"] = [
            {
                "model_id": "example/model-a",
                "role": "judge",
                "catalog_verified": True,
                "catalog_snapshot_sha256": SNAPSHOT,
                "context_window": 32768,
                "supports_json_mode": True,
                "input_usd_per_mtok": "0.1",
                "output_usd_per_mtok": "0.4",
            },
            {
                "model_id": "openrouter/auto",
                "role": "judge",
            },
        ]
        selection = select(document, "live")
        self.assertEqual(selection.decision, "selected")
        self.assertEqual(len(selection.approved), 1)
        self.assertEqual(len(selection.rejected), 1)
        payload = selection_to_dict(selection)
        self.assertEqual(payload["rejected"][0]["model_id"], "openrouter/auto")
        self.assertIn("AUTO_ROUTER", payload["rejected"][0]["reasons"])

    def test_no_judge_means_blocked(self):
        document = policy_document()
        document["candidates"] = [
            {"model_id": "example/model-a", "role": "judge", "catalog_verified": False}
        ]
        selection = select(document, "live")
        self.assertEqual(selection.decision, "blocked")

    def test_unknown_document_key_raises(self):
        document = policy_document()
        document["unexpected"] = True
        with self.assertRaises(ModelPolicyError):
            parse_models_document(document)

    def test_negative_examples_are_rejected_for_the_declared_reason(self):
        document = json.loads(
            (PACKAGE_ROOT / "data/models.json").read_text(encoding="utf-8")
        )
        results = audit_negative_examples(document)
        self.assertTrue(results)
        for result in results:
            self.assertTrue(result["ok"], result)

    def test_actual_document_blocks_live_and_admits_stub(self):
        policy_object, _ = load_models(PACKAGE_ROOT / "data/models.json")
        self.assertIsNone(policy_object.catalog_snapshot_sha256)
        document = json.loads(
            (PACKAGE_ROOT / "data/models.json").read_text(encoding="utf-8")
        )
        live = select(document, "live")
        stub = select(document, "stub")
        self.assertEqual(live.decision, "blocked")
        self.assertEqual(stub.decision, "selected")
        self.assertTrue(all(item.mode == "stub" for item in stub.approved))
        self.assertTrue(all(item.approved for item in stub.approved))


if __name__ == "__main__":
    unittest.main()
