from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from grading import cli
from grading.catalog import parse_catalog
from grading.transport import ApiKeyError
from tests.helpers import ITEMS_PATH
from tests.test_openrouter_transport import (
    MODEL_ID,
    catalog_document,
    confirmed_budget,
)


def run(*args: str) -> tuple[int, str]:
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        code = cli.main(["--items", str(ITEMS_PATH), *args])
    return code, buffer.getvalue()


class CliTests(unittest.TestCase):
    def test_validate_succeeds(self):
        code, output = run("validate")
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["items"], 24)
        self.assertEqual(payload["units"], 48)
        self.assertEqual(payload["selection"]["live"]["decision"], "blocked")
        self.assertEqual(payload["selection"]["stub"]["decision"], "selected")
        self.assertFalse(payload["catalog"]["verified"])
        self.assertIn("CATALOG_UNCONFIRMED", payload["catalog"]["reasons"])

    def test_live_budget_check_is_blocked(self):
        code, output = run("budget-check", "--mode", "live")
        self.assertEqual(code, 2)
        payload = json.loads(output)
        self.assertFalse(payload["allowed"])
        self.assertIn("BILL_UNCONFIRMED", payload["reasons"])
        self.assertIn("PRICE_BOOK_UNCONFIRMED", payload["reasons"])

    def test_stub_budget_check_is_allowed(self):
        code, output = run("budget-check", "--mode", "stub")
        self.assertEqual(code, 0)
        payload = json.loads(output)
        self.assertTrue(payload["allowed"])
        self.assertTrue(payload["simulated"])

    def test_live_run_refuses_at_model_selection(self):
        code, output = run("live-run")
        self.assertEqual(code, 20)
        payload = json.loads(output)
        self.assertTrue(payload["blocked"])
        self.assertEqual(payload["stage"], "model-selection")
        self.assertIn("CATALOG_UNVERIFIED", payload["reasons"])

    def test_stub_run_writes_reports(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            code, output = run("stub-run", "--out", temp_dir)
            self.assertEqual(code, 0)
            summary = json.loads(output)
            self.assertTrue(summary["ok"])
            self.assertFalse(summary["authoritative"])
            for name in ("manifest.json", "compare.json", "compare.md", "judge.jsonl", "requests.jsonl"):
                path = Path(temp_dir) / name
                self.assertTrue(path.exists(), name)
            compare = json.loads((Path(temp_dir) / "compare.json").read_text(encoding="utf-8"))
            self.assertTrue(compare["fail_closed"]["ok"])
            self.assertEqual(compare["counts"]["total_units"], 48)
            manifest = json.loads((Path(temp_dir) / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["counts"]["total_units"], 48)
            self.assertTrue(manifest["fail_closed_ok"])
            self.assertFalse(manifest["billed"])
            self.assertFalse(manifest["network_used"])
            self.assertFalse(manifest["authoritative"])

    def _admitted_fixtures(self, temp_dir: str):
        from tests.helpers import PACKAGE_ROOT

        catalog = parse_catalog(catalog_document())
        models = json.loads((PACKAGE_ROOT / "data/models.json").read_text(encoding="utf-8"))
        models["catalog_snapshot_sha256"] = catalog.snapshot_sha256
        models["candidates"].append(
            {
                "model_id": MODEL_ID,
                "role": "judge",
                "catalog_verified": True,
                "catalog_snapshot_sha256": catalog.snapshot_sha256,
                "context_window": 32768,
                "supports_json_mode": True,
                "input_usd_per_mtok": "1.00",
                "output_usd_per_mtok": "2.00",
            }
        )
        root = Path(temp_dir)
        models_path = root / "models.json"
        catalog_path = root / "catalog.json"
        budget_path = root / "budget.json"
        models_path.write_text(json.dumps(models), encoding="utf-8")
        catalog_path.write_text(json.dumps(catalog_document()), encoding="utf-8")
        budget_path.write_text(
            json.dumps(confirmed_budget(max_requests=100)),
            encoding="utf-8",
        )
        return models_path, catalog_path, budget_path, catalog

    def test_live_run_requires_both_explicit_flags_and_reads_no_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_path, _catalog_path, _budget_path, _catalog = self._admitted_fixtures(
                temp_dir
            )
            for args in (
                ("live-run",),
                ("live-run", "--send"),
                ("live-run", "--acknowledge-live-charge"),
            ):
                with mock.patch.object(cli, "MODELS_PATH", models_path), mock.patch.object(
                    cli,
                    "read_api_key_from_env",
                    side_effect=AssertionError("key must not be read"),
                ):
                    code, output = run(*args)
                self.assertEqual(code, 20, output)
                payload = json.loads(output)
                self.assertEqual(payload["stage"], "explicit-invocation")
                self.assertIn("EXPLICIT_SEND_REQUIRED", payload["reasons"])
                self.assertIn("LIVE_CHARGE_ACK_REQUIRED", payload["reasons"])

    def test_live_run_checks_catalog_and_bill_before_the_key(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_path, catalog_path, budget_path, _catalog = self._admitted_fixtures(
                temp_dir
            )
            with mock.patch.object(cli, "MODELS_PATH", models_path), mock.patch.object(
                cli,
                "CATALOG_PATH",
                cli.DATA_DIR / "openrouter_catalog.json",
            ), mock.patch.object(
                cli,
                "read_api_key_from_env",
                side_effect=AssertionError("key must not be read before catalog"),
            ):
                code, output = run("live-run", "--send", "--acknowledge-live-charge")
            self.assertEqual(code, 20, output)
            self.assertEqual(json.loads(output)["stage"], "catalog")

            with mock.patch.object(cli, "MODELS_PATH", models_path), mock.patch.object(
                cli, "CATALOG_PATH", catalog_path
            ), mock.patch.object(
                cli,
                "BUDGET_PATH",
                cli.DATA_DIR / "budget.json",
            ), mock.patch.object(
                cli,
                "read_api_key_from_env",
                side_effect=AssertionError("key must not be read before bill"),
            ):
                code, output = run("live-run", "--send", "--acknowledge-live-charge")
            self.assertEqual(code, 20, output)
            self.assertEqual(json.loads(output)["stage"], "pre-run-bill")

    def test_live_run_reaches_key_only_after_all_other_gates(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            models_path, catalog_path, budget_path, _catalog = self._admitted_fixtures(
                temp_dir
            )
            with mock.patch.object(cli, "MODELS_PATH", models_path), mock.patch.object(
                cli, "CATALOG_PATH", catalog_path
            ), mock.patch.object(
                cli, "BUDGET_PATH", budget_path
            ), mock.patch.object(
                cli,
                "read_api_key_from_env",
                side_effect=ApiKeyError("API_KEY_MISSING", "OPENROUTER_API_KEY is not set"),
            ):
                code, output = run("live-run", "--send", "--acknowledge-live-charge")
            self.assertEqual(code, 20, output)
            payload = json.loads(output)
            self.assertEqual(payload["stage"], "credential")
            self.assertIn("API_KEY_MISSING", payload["reasons"])

    def test_catalog_check_reports_unconfirmed(self):
        code, output = run("catalog-check")
        self.assertEqual(code, 2)
        payload = json.loads(output)
        self.assertFalse(payload["verified"])
        self.assertIn("CATALOG_UNCONFIRMED", payload["reasons"])



if __name__ == "__main__":
    unittest.main()
