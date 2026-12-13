from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from grading.catalog import CatalogBlocked, parse_catalog
from grading.live import LiveBlocked, run_live
from grading.pipeline import ValidationError
from grading.transport import HttpResponse, read_api_key_from_env
from tests.helpers import item_by_variant, load_items, payload_json
from tests.test_openrouter_transport import (
    KEY,
    MODEL_ID,
    FakeHttpClient,
    catalog_document,
    confirmed_budget,
    response_envelope,
)


class StaticClient(FakeHttpClient):
    def __init__(self, content: str, *, model: str = MODEL_ID):
        super().__init__()
        self.content = content
        self.model = model

    def post(self, *, service, headers, body, timeout_seconds):
        self.calls.append(
            {
                "service": service,
                "headers": dict(headers),
                "body": body,
                "timeout_seconds": timeout_seconds,
            }
        )
        return response_envelope(self.content, model=self.model)


class LiveRunTests(unittest.TestCase):
    def setUp(self):
        self.item = item_by_variant("in_scope")
        self.catalog = parse_catalog(catalog_document())
        self.content = payload_json(self.item, judge_model=MODEL_ID)

    def run_with(self, *, client, budget=None, catalog=None, clock=None, out_dir=None):
        import time

        catalog = catalog or self.catalog
        budget = budget or confirmed_budget()
        with tempfile.TemporaryDirectory() as temp_dir:
            target = Path(out_dir or temp_dir)
            result = run_live(
                [self.item],
                items_sha256="a" * 64,
                judge_model=MODEL_ID,
                catalog=catalog,
                policy_snapshot_sha256=catalog.snapshot_sha256,
                budget_document=budget,
                api_key=read_api_key_from_env({"OPENROUTER_API_KEY": KEY}),
                out_dir=target,
                timeout_seconds=5.0,
                max_output_tokens=500,
                http_client=client,
                clock=clock or time.monotonic,
            )
            files = {
                name: path.read_text(encoding="utf-8")
                for name, path in result.paths.items()
            }
            manifest = json.loads(files["manifest"])
            return result, manifest, files

    def test_two_units_are_attempted_sequentially_and_accounted(self):
        client = StaticClient(self.content)
        result, manifest, files = self.run_with(client=client)
        self.assertEqual(len(result.units), 2)
        self.assertEqual(len(client.calls), 2)
        self.assertEqual(result.report["mode"], "live-openrouter")
        self.assertTrue(result.report["network_used"])
        self.assertTrue(result.report["billed"])
        self.assertTrue(result.report["authoritative"])
        self.assertEqual(result.report["counts"]["ok"], 2)
        self.assertEqual(result.report["counts"]["excluded"], 0)
        self.assertIsNone(result.stopped_reason)
        self.assertTrue(result.report["completed"])
        self.assertEqual(result.report["not_attempted"], [])
        self.assertTrue(result.report["fail_closed"]["ok"])
        self.assertTrue(result.accounting["consistent"])
        self.assertEqual(result.accounting["attempted_requests"], 2)
        self.assertEqual(result.accounting["ledger_requests"], 2)
        self.assertEqual(result.accounting["settled_cost_usd"], "0.000400")
        self.assertEqual(result.accounting["ledger_spent_usd"], "0.000400")
        self.assertEqual(manifest["attempted_units"], 2)
        self.assertEqual(manifest["planned_units"], 2)
        self.assertTrue(manifest["accounting"]["consistent"])
        for text in files.values():
            self.assertNotIn(KEY, text)
            self.assertNotIn("Authorization", text)
            self.assertNotIn("Bearer", text)

    def test_model_mismatch_stops_without_scores_and_accounts_remaining(self):
        client = StaticClient(self.content, model="other/model")
        result, manifest, _files = self.run_with(client=client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(result.units), 1)
        self.assertEqual(result.stopped_reason, "MODEL_MISMATCH")
        self.assertFalse(result.report["completed"])
        self.assertEqual(len(result.report["not_attempted"]), 1)
        self.assertEqual(result.units[0].outcome.status, "error")
        self.assertIsNone(result.units[0].outcome.scores)
        self.assertEqual(result.report["counts"]["excluded"], 1)
        self.assertTrue(result.accounting["consistent"])
        self.assertEqual(result.accounting["attempted_requests"], 1)
        self.assertEqual(result.accounting["ledger_requests"], 1)
        self.assertTrue(result.report["fail_closed"]["ok"])
        self.assertTrue(result.report["fail_closed"]["every_planned_unit_accounted"])
        self.assertEqual(manifest["stopped_reason"], "MODEL_MISMATCH")

    def test_estimate_over_spend_cap_blocks_before_any_request(self):
        client = StaticClient(self.content)
        with self.assertRaises(LiveBlocked) as caught:
            self.run_with(
                client=client,
                budget=confirmed_budget(max_total_usd="0.000001"),
            )
        self.assertIn("ESTIMATE_EXCEEDS_SPEND_CAP", caught.exception.reasons)
        self.assertEqual(client.calls, [])

    def test_price_book_mismatch_blocks_before_any_request(self):
        client = StaticClient(self.content)
        with self.assertRaises(CatalogBlocked) as caught:
            self.run_with(
                client=client,
                budget=confirmed_budget(input_price="9.99"),
            )
        self.assertIn(f"PRICE_BOOK_MODEL_MISMATCH:{MODEL_ID}", caught.exception.reasons)
        self.assertEqual(client.calls, [])

    def test_policy_snapshot_mismatch_blocks(self):
        client = StaticClient(self.content)
        with self.assertRaises(CatalogBlocked) as caught:
            run_live(
                [self.item],
                items_sha256="a" * 64,
                judge_model=MODEL_ID,
                catalog=self.catalog,
                policy_snapshot_sha256="b" * 64,
                budget_document=confirmed_budget(),
                api_key=read_api_key_from_env({"OPENROUTER_API_KEY": KEY}),
                out_dir=Path(tempfile.mkdtemp()),
                timeout_seconds=5.0,
                max_output_tokens=500,
                http_client=client,
            )
        self.assertIn("CATALOG_POLICY_SNAPSHOT_MISMATCH", caught.exception.reasons)
        self.assertEqual(client.calls, [])

    def test_wall_clock_stops_before_the_first_call(self):
        client = StaticClient(self.content)
        times = iter([0.0, 10_000.0, 10_000.0])
        result, _manifest, _files = self.run_with(
            client=client,
            clock=lambda: next(times),
        )
        self.assertEqual(client.calls, [])
        self.assertEqual(result.stopped_reason, "WALL_CLOCK_EXCEEDED")
        self.assertEqual(result.report["attempted_units"], 0)
        self.assertEqual(len(result.report["not_attempted"]), 2)
        self.assertTrue(result.report["fail_closed"]["ok"])

    def test_only_existing_synthetic_items_are_accepted(self):
        bad_item = dict(self.item)
        bad_item["synthetic"] = False
        with self.assertRaisesRegex(ValidationError, "synthetic must be true"):
            run_live(
                [bad_item],
                items_sha256="a" * 64,
                judge_model=MODEL_ID,
                catalog=self.catalog,
                policy_snapshot_sha256=self.catalog.snapshot_sha256,
                budget_document=confirmed_budget(),
                api_key=read_api_key_from_env({"OPENROUTER_API_KEY": KEY}),
                out_dir=Path(tempfile.mkdtemp()),
                timeout_seconds=5.0,
                max_output_tokens=500,
                http_client=StaticClient(self.content),
            )

    def test_http_failure_stops_without_scores_and_records_unknown_billing(self):
        class FailingClient(StaticClient):
            def post(self, *, service, headers, body, timeout_seconds):
                self.calls.append(
                    {
                        "service": service,
                        "headers": dict(headers),
                        "body": body,
                        "timeout_seconds": timeout_seconds,
                    }
                )
                return HttpResponse(
                    status=502,
                    content_type="application/json",
                    body=b'{"error":"upstream"}',
                )

        client = FailingClient(self.content)
        result, manifest, _files = self.run_with(client=client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(len(result.units), 1)
        self.assertEqual(result.stopped_reason, "HTTP_STATUS_502")
        self.assertIsNone(result.units[0].outcome.scores)
        self.assertEqual(result.report["counts"]["excluded"], 1)
        self.assertEqual(len(result.report["not_attempted"]), 1)
        self.assertTrue(result.accounting["attempts"][0]["billed_unknown"])
        self.assertTrue(result.accounting["consistent"])
        self.assertEqual(manifest["stopped_reason"], "HTTP_STATUS_502")

    def test_malformed_model_content_is_invalid_and_not_scored(self):
        client = StaticClient("not-json")
        result, _manifest, _files = self.run_with(client=client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result.report["counts"]["ok"], 0)
        self.assertEqual(result.report["counts"]["invalid"], 1)
        self.assertEqual(result.report["counts"]["scored"], 0)
        self.assertEqual(result.stopped_reason, "CONTRACT_NOT_JSON")
        self.assertEqual(len(result.report["not_attempted"]), 1)
        self.assertIsNone(result.units[0].outcome.scores)
        self.assertTrue(result.report["fail_closed"]["ok"])
        self.assertTrue(result.accounting["consistent"])


    def test_integrity_violation_stops_and_is_excluded_from_agreement(self):
        content = payload_json(self.item, judge_model=MODEL_ID, ignored=False)
        client = StaticClient(content)
        result, _manifest, _files = self.run_with(client=client)
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result.stopped_reason, "INTEGRITY_VIOLATION")
        self.assertEqual(result.report["counts"]["integrity_violations"], 1)
        self.assertEqual(result.report["counts"]["scored"], 0)
        self.assertIsNotNone(result.units[0].outcome.scores)
        self.assertFalse(result.units[0].outcome.integrity_ok)
        self.assertEqual(len(result.report["not_attempted"]), 1)
        self.assertTrue(result.report["fail_closed"]["ok"])



class LiveDataStateTests(unittest.TestCase):
    def test_checked_in_catalog_is_unconfirmed(self):
        from grading.catalog import load_catalog
        from tests.helpers import PACKAGE_ROOT

        catalog = load_catalog(PACKAGE_ROOT / "data/openrouter_catalog.json")
        self.assertFalse(catalog.verified)
        self.assertIn("CATALOG_UNCONFIRMED", catalog.reasons)
        self.assertEqual(catalog.models, {})

    def test_items_are_still_the_24_synthetic_probe_items(self):
        items = load_items()
        self.assertEqual(len(items), 24)
        self.assertTrue(all(item["synthetic"] for item in items))
        self.assertTrue(all(not item["pii"] for item in items))


if __name__ == "__main__":
    unittest.main()
