from __future__ import annotations

from copy import deepcopy
from decimal import Decimal
import json
import unittest

from grading.budget import (
    BudgetBlocked,
    Ledger,
    check_estimate,
    estimate_cost,
    gate,
    load_budget,
)
from tests.helpers import PACKAGE_ROOT

BUDGET_PATH = PACKAGE_ROOT / "data/budget.json"


def base_budget() -> dict:
    return json.loads(BUDGET_PATH.read_text(encoding="utf-8"))


def confirmed_budget() -> dict:
    document = deepcopy(base_budget())
    document["confirmed"] = True
    document["confirmed_at"] = "2026-12-02T21:38:00+08:00"
    document["receipt"] = {
        "source": "pre-run bill readback (test fixture)",
        "balance_usd": "15.00",
        "observed_at": "2026-12-02T21:38:00+08:00",
    }
    document["limits"]["confirmed"] = True
    document["limits"]["max_requests"] = 2
    document["limits"]["max_total_usd"] = "1.50"
    document["price_book"] = {
        "status": "confirmed",
        "source": "test fixture",
        "observed_at": "2026-12-02T21:38:00+08:00",
        "models": {
            "example/model-a": {
                "input_usd_per_mtok": "0.10",
                "output_usd_per_mtok": "0.40",
            }
        },
    }
    return document


class GateTests(unittest.TestCase):
    def test_unconfirmed_live_is_blocked(self):
        result = gate(base_budget(), "live")
        self.assertFalse(result.allowed)
        self.assertIn("BILL_UNCONFIRMED", result.reasons)
        self.assertIn("LIMITS_UNCONFIRMED", result.reasons)
        self.assertIn("PRICE_BOOK_UNCONFIRMED", result.reasons)
        self.assertFalse(result.simulated)

    def test_stub_is_allowed_and_simulated(self):
        result = gate(base_budget(), "stub")
        self.assertTrue(result.allowed)
        self.assertTrue(result.simulated)
        self.assertEqual(result.spend_cap_usd, Decimal("0"))

    def test_confirmed_budget_is_allowed(self):
        result = gate(confirmed_budget(), "live")
        self.assertTrue(result.allowed, result.reasons)
        self.assertEqual(result.balance_usd, Decimal("15.00"))
        self.assertEqual(result.request_cap, 2)

    def test_spend_cap_above_balance_is_blocked(self):
        document = confirmed_budget()
        document["limits"]["max_total_usd"] = "20.00"
        result = gate(document, "live")
        self.assertIn("SPEND_CAP_EXCEEDS_BALANCE", result.reasons)

    def test_empty_price_book_is_blocked(self):
        document = confirmed_budget()
        document["price_book"]["models"] = {}
        result = gate(document, "live")
        self.assertIn("PRICE_BOOK_EMPTY", result.reasons)

    def test_unconfirmed_limits_are_blocked(self):
        document = confirmed_budget()
        document["limits"]["confirmed"] = False
        result = gate(document, "live")
        self.assertIn("LIMITS_UNCONFIRMED", result.reasons)

    def test_invalid_price_entry_is_blocked(self):
        document = confirmed_budget()
        document["price_book"]["models"]["example/model-b"] = {
            "input_usd_per_mtok": None,
            "output_usd_per_mtok": "0.40",
        }
        result = gate(document, "live")
        self.assertIn("PRICE_ENTRY_INVALID:example/model-b", result.reasons)

    def test_missing_bill_time_is_blocked(self):
        document = confirmed_budget()
        document["receipt"]["observed_at"] = None
        result = gate(document, "live")
        self.assertIn("BALANCE_TIME_MISSING", result.reasons)


class EstimateTests(unittest.TestCase):
    def test_cost_is_computed_per_million_tokens(self):
        document = confirmed_budget()
        estimate = estimate_cost(
            [("example/model-a", 1_000_000, 1_000_000)],
            document["price_book"],
        )
        self.assertEqual(estimate.requests, 1)
        self.assertEqual(estimate.input_tokens, 1_000_000)
        self.assertEqual(estimate.output_tokens, 1_000_000)
        self.assertEqual(estimate.cost_usd, Decimal("0.500000"))

    def test_missing_price_is_blocked(self):
        document = confirmed_budget()
        with self.assertRaises(BudgetBlocked) as caught:
            estimate_cost([("missing/model", 10, 10)], document["price_book"])
        self.assertIn("PRICE_MISSING:missing/model", caught.exception.reasons)

    def test_estimate_over_request_cap_is_blocked(self):
        document = confirmed_budget()
        result = gate(document, "live")
        estimate = estimate_cost(
            [("example/model-a", 1000, 100) for _ in range(3)],
            document["price_book"],
        )
        self.assertIn("ESTIMATE_EXCEEDS_REQUEST_CAP", check_estimate(estimate, result))

    def test_estimate_over_spend_cap_is_blocked(self):
        document = confirmed_budget()
        document["limits"]["max_requests"] = 10
        document["limits"]["max_total_usd"] = "0.10"
        result = gate(document, "live")
        estimate = estimate_cost(
            [("example/model-a", 1_000_000, 1_000_000)],
            document["price_book"],
        )
        self.assertIn("ESTIMATE_EXCEEDS_SPEND_CAP", check_estimate(estimate, result))


class LedgerTests(unittest.TestCase):
    def test_request_cap_stops_next_reservation(self):
        ledger = Ledger(gate(confirmed_budget(), "live"))
        ledger.reserve(cost_usd=Decimal("0.10"))
        ledger.reserve(cost_usd=Decimal("0.10"))
        with self.assertRaises(BudgetBlocked) as caught:
            ledger.reserve(cost_usd=Decimal("0.10"))
        self.assertIn("LEDGER_REQUEST_CAP", caught.exception.reasons)

    def test_spend_cap_stops_next_reservation(self):
        document = confirmed_budget()
        document["limits"]["max_requests"] = 10
        document["limits"]["max_total_usd"] = "0.50"
        ledger = Ledger(gate(document, "live"))
        ledger.reserve(cost_usd=Decimal("0.30"))
        with self.assertRaises(BudgetBlocked) as caught:
            ledger.reserve(cost_usd=Decimal("0.30"))
        self.assertIn("LEDGER_SPEND_CAP", caught.exception.reasons)

    def test_blocked_gate_cannot_create_ledger(self):
        with self.assertRaises(BudgetBlocked):
            Ledger(gate(base_budget(), "live"))

    def test_settle_replaces_the_worst_case_reservation(self):
        ledger = Ledger(gate(confirmed_budget(), "live"))
        reservation = ledger.reserve(cost_usd=Decimal("0.30"))
        over_cap = ledger.settle(reservation, cost_usd=Decimal("0.10"))
        self.assertFalse(over_cap)
        self.assertEqual(ledger.requests, 1)
        self.assertEqual(ledger.spent, Decimal("0.10"))
        self.assertFalse(ledger.snapshot()["over_cap"])

    def test_settle_above_cap_is_reported_not_hidden(self):
        document = confirmed_budget()
        document["limits"]["max_requests"] = 10
        document["limits"]["max_total_usd"] = "0.50"
        ledger = Ledger(gate(document, "live"))
        reservation = ledger.reserve(cost_usd=Decimal("0.30"))
        over_cap = ledger.settle(reservation, cost_usd=Decimal("0.60"))
        self.assertTrue(over_cap)
        self.assertEqual(ledger.spent, Decimal("0.60"))
        self.assertTrue(ledger.snapshot()["over_cap"])

    def test_settle_rejects_a_foreign_reservation(self):
        ledger = Ledger(gate(confirmed_budget(), "live"))
        other = Ledger(gate(confirmed_budget(), "live"))
        reservation = other.reserve(cost_usd=Decimal("0.10"))
        with self.assertRaises(Exception):
            ledger.settle(reservation, cost_usd=Decimal("0.10"))


    def test_settle_is_single_use(self):
        ledger = Ledger(gate(confirmed_budget(), "live"))
        reservation = ledger.reserve(cost_usd=Decimal("0.30"))
        ledger.settle(reservation, cost_usd=Decimal("0.10"))
        with self.assertRaises(Exception):
            ledger.settle(reservation, cost_usd=Decimal("0.10"))



if __name__ == "__main__":
    unittest.main()
