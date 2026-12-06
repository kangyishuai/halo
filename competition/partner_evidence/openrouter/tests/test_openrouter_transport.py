from __future__ import annotations

from dataclasses import replace
from decimal import Decimal
import json
import threading
import unittest
from unittest import mock

from grading import transport as transport_module
from grading.budget import BudgetBlocked, Ledger, gate
from grading.catalog import (
    SERVICE_PIN,
    CatalogBlocked,
    ModelPin,
    ServicePin,
    parse_catalog,
    require_price_book_model,
    snapshot_digest,
)
from grading.judge import JudgeRunner, TransportError
from grading.transport import (
    HttpsJsonClient,
    HttpResponse,
    OpenRouterTransport,
    read_api_key_from_env,
)
from tests.helpers import (
    JUDGE_MODEL,
    item_by_variant,
    make_request,
    payload_json,
)

MODEL_ID = "example/model-a"
SOURCE = "https://openrouter.ai/api/v1/models (test fixture)"
OBSERVED_AT = "2026-12-02T00:00:00+00:00"
KEY = "sk-or-v1-" + "a" * 48


def catalog_document(
    *,
    model_id: str = MODEL_ID,
    service: dict | None = None,
    source: str = SOURCE,
    models_override: dict | None = None,
    status: str = "confirmed",
) -> dict:
    service_pin = ServicePin(**SERVICE_PIN)
    model_pin = ModelPin(
        model_id=model_id,
        context_window=32768,
        supports_json_mode=True,
        input_usd_per_mtok=Decimal("1.00"),
        output_usd_per_mtok=Decimal("2.00"),
    )
    models = {model_id: model_pin}
    document = {
        "version": "openrouter-catalog-1",
        "status": status,
        "source": source,
        "observed_at": OBSERVED_AT,
        "service": service or service_pin.as_dict(),
        "models": (
            {model_id: model_pin.as_dict()} if models_override is None else models_override
        ),
        "snapshot_sha256": snapshot_digest(
            version="openrouter-catalog-1",
            service=service_pin,
            source=source,
            observed_at=OBSERVED_AT,
            models=models,
        ),
        "note": "test fixture",
    }
    return document


def confirmed_budget(
    *,
    model_id: str = MODEL_ID,
    max_requests: int = 10,
    max_total_usd: str = "1.50",
    input_price: str = "1.00",
    output_price: str = "2.00",
) -> dict:
    return {
        "version": "1.0",
        "currency": "USD",
        "mode": "test",
        "confirmed": True,
        "confirmed_at": OBSERVED_AT,
        "confirmed_by": "test fixture",
        "receipt": {
            "source": "pre-run bill readback (test fixture)",
            "balance_usd": "15.00",
            "observed_at": OBSERVED_AT,
        },
        "limits": {
            "confirmed": True,
            "max_requests": max_requests,
            "max_total_usd": max_total_usd,
            "max_input_tokens_per_request": 1600,
            "max_output_tokens_per_request": 500,
            "max_wall_clock_seconds": 600,
        },
        "price_book": {
            "status": "confirmed",
            "source": "test fixture",
            "observed_at": OBSERVED_AT,
            "models": {
                model_id: {
                    "input_usd_per_mtok": input_price,
                    "output_usd_per_mtok": output_price,
                }
            },
        },
        "stub": {"allowed": True, "simulated_cost_usd": "0.00"},
    }


def response_envelope(
    content: str,
    *,
    model: str = MODEL_ID,
    prompt_tokens: int = 100,
    completion_tokens: int = 50,
    cost: str | None = "0.000200",
    include_usage: bool = True,
    choices: list | None = None,
) -> HttpResponse:
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    if cost is not None:
        usage["cost"] = cost
    envelope = {
        "id": "gen-test",
        "model": model,
        "choices": (
            [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ]
            if choices is None
            else choices
        ),
    }
    if include_usage:
        envelope["usage"] = usage
    return HttpResponse(
        status=200,
        content_type="application/json; charset=utf-8",
        body=json.dumps(envelope).encode("utf-8"),
    )


class FakeHttpClient:
    def __init__(self, *, response: HttpResponse | None = None, error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[dict] = []

    def post(self, *, service, headers, body, timeout_seconds):
        self.calls.append(
            {
                "service": service,
                "headers": dict(headers),
                "body": body,
                "timeout_seconds": timeout_seconds,
            }
        )
        if self.error is not None:
            raise self.error
        assert self.response is not None
        return self.response


class CatalogTests(unittest.TestCase):
    def test_unconfirmed_placeholder_blocks(self):
        catalog = parse_catalog(
            {
                "version": "openrouter-catalog-1",
                "status": "unconfirmed",
                "source": None,
                "observed_at": None,
                "snapshot_sha256": None,
                "service": ServicePin(**SERVICE_PIN).as_dict(),
                "models": {},
            }
        )
        self.assertFalse(catalog.verified)
        self.assertIn("CATALOG_UNCONFIRMED", catalog.reasons)
        with self.assertRaises(CatalogBlocked):
            catalog.model(MODEL_ID)

    def test_confirmed_catalog_accepts_only_the_exact_model(self):
        catalog = parse_catalog(catalog_document())
        self.assertTrue(catalog.verified, catalog.reasons)
        self.assertEqual(catalog.model(MODEL_ID).model_id, MODEL_ID)
        with self.assertRaises(CatalogBlocked) as caught:
            catalog.model("other/model")
        self.assertIn("MODEL_NOT_IN_CATALOG:other/model", caught.exception.reasons)

    def test_snapshot_tamper_blocks(self):
        document = catalog_document()
        document["source"] = "https://example.invalid/not-the-recorded-source"
        catalog = parse_catalog(document)
        self.assertFalse(catalog.verified)
        self.assertIn("CATALOG_SNAPSHOT_MISMATCH", catalog.reasons)

    def test_service_swap_blocks(self):
        document = catalog_document()
        document["service"]["host"] = "evil.example"
        catalog = parse_catalog(document)
        self.assertFalse(catalog.verified)
        self.assertTrue(any("CATALOG_SERVICE_INVALID" in reason for reason in catalog.reasons))

    def test_variant_suffix_is_not_a_fixed_model(self):
        document = catalog_document(model_id="example/model-a:free")
        catalog = parse_catalog(document)
        self.assertFalse(catalog.verified)
        self.assertTrue(any("CATALOG_MODEL_INVALID" in reason for reason in catalog.reasons))

    def test_price_book_must_match_the_catalog(self):
        catalog = parse_catalog(catalog_document())
        price_book = confirmed_budget()["price_book"]
        self.assertEqual(
            require_price_book_model(catalog, MODEL_ID, price_book).model_id,
            MODEL_ID,
        )
        with self.assertRaises(CatalogBlocked) as caught:
            require_price_book_model(
                catalog,
                MODEL_ID,
                {
                    "models": {
                        MODEL_ID: {
                            "input_usd_per_mtok": "9.99",
                            "output_usd_per_mtok": "2.00",
                        }
                    }
                },
            )
        self.assertIn(f"PRICE_BOOK_MODEL_MISMATCH:{MODEL_ID}", caught.exception.reasons)

    def test_stub_model_is_not_a_live_catalog_model(self):
        document = catalog_document(model_id="stub/local-judge-a")
        catalog = parse_catalog(document)
        self.assertFalse(catalog.verified)
        self.assertTrue(any("CATALOG_MODEL_INVALID" in reason for reason in catalog.reasons))



class TransportTests(unittest.TestCase):
    def setUp(self):
        self.item = item_by_variant("in_scope")
        self.candidate = self.item["candidate_outputs"][0]
        self.request = make_request(
            self.item,
            self.candidate,
            judge_model=MODEL_ID,
            max_output_tokens=500,
        )
        self.valid_content = payload_json(self.item, judge_model=MODEL_ID)

    def build(
        self,
        *,
        budget: dict | None = None,
        catalog=None,
        response: HttpResponse | None = None,
        error: Exception | None = None,
        max_output_tokens: int = 500,
        timeout_seconds: float = 5.0,
    ):
        budget = budget or confirmed_budget()
        gate_result = gate(budget, "live")
        self.assertTrue(gate_result.allowed, gate_result.reasons)
        ledger = Ledger(gate_result)
        catalog = catalog or parse_catalog(catalog_document())
        api_key = read_api_key_from_env({"OPENROUTER_API_KEY": KEY})
        fake = FakeHttpClient(response=response, error=error)
        transport = OpenRouterTransport(
            api_key=api_key,
            catalog=catalog,
            model_id=MODEL_ID,
            ledger=ledger,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
            http_client=fake,
        )
        return transport, fake, ledger

    def grade(self, transport):
        runner = JudgeRunner(transport, judge_model=MODEL_ID)
        return runner.grade(
            item=self.item,
            candidate=self.candidate,
            request=self.request,
            simulated=False,
            simulated_cost_usd=Decimal("0"),
        )

    def test_completion_and_attempt_keep_finish_reason(self):
        transport, _fake, _ledger = self.build(
            response=response_envelope(self.valid_content)
        )
        completion = transport.completion(self.request)
        self.assertEqual(completion.finish_reason, "stop")
        self.assertEqual(transport.attempts[0].finish_reason, "stop")
        self.assertEqual(
            transport.accounting_snapshot()["attempts"][0]["finish_reason"], "stop"
        )

    def test_successful_call_is_pinned_and_accounted(self):
        transport, fake, ledger = self.build(
            response=response_envelope(self.valid_content)
        )
        content = transport.complete(self.request)
        self.assertEqual(content, self.valid_content)
        self.assertEqual(len(fake.calls), 1)
        call = fake.calls[0]
        self.assertEqual(call["service"].as_dict(), SERVICE_PIN)
        self.assertEqual(call["timeout_seconds"], 5.0)
        self.assertIn("Authorization", call["headers"])
        self.assertEqual(call["headers"]["Authorization"], f"Bearer {KEY}")
        body = json.loads(call["body"].decode("utf-8"))
        self.assertEqual(body["model"], MODEL_ID)
        self.assertEqual(body["max_tokens"], 500)
        self.assertFalse(body["stream"])
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["provider"], {"allow_fallbacks": False})
        self.assertEqual(body["usage"], {"include": True})
        self.assertNotIn(KEY, call["body"].decode("utf-8"))
        self.assertNotIn(KEY, call["service"].url)

        accounting = transport.accounting_snapshot()
        self.assertEqual(accounting["attempted_requests"], 1)
        self.assertEqual(accounting["ledger_requests"], 1)
        self.assertEqual(accounting["settled_cost_usd"], "0.000200")
        self.assertEqual(accounting["ledger_spent_usd"], "0.000200")
        self.assertEqual(ledger.spent, Decimal("0.000200"))
        self.assertTrue(accounting["consistent"])
        self.assertTrue(accounting["request_count_matches"])
        self.assertTrue(accounting["spend_matches"])
        self.assertNotIn(KEY, json.dumps(accounting))
        self.assertNotIn("Authorization", json.dumps(accounting))
        self.assertNotIn("headers", accounting)

    def test_budget_overrun_sends_nothing_and_has_no_scores(self):
        budget = confirmed_budget(max_total_usd="0.000001")
        transport, fake, _ledger = self.build(
            budget=budget,
            response=response_envelope(self.valid_content),
        )
        with self.assertRaises(BudgetBlocked) as caught:
            transport.complete(self.request)
        self.assertIn("LEDGER_SPEND_CAP", caught.exception.reasons)
        self.assertEqual(fake.calls, [])
        accounting = transport.accounting_snapshot()
        self.assertEqual(accounting["attempted_requests"], 0)
        self.assertEqual(accounting["ledger_requests"], 0)
        self.assertTrue(accounting["consistent"])

        outcome = self.grade(transport)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "BUDGET_BLOCKED")
        self.assertIsNone(outcome.scores)
        self.assertEqual(fake.calls, [])

    def test_request_cap_overrun_sends_nothing(self):
        transport, fake, _ledger = self.build(
            budget=confirmed_budget(max_requests=1),
            response=response_envelope(self.valid_content),
        )
        transport.complete(self.request)
        with self.assertRaises(BudgetBlocked) as caught:
            transport.complete(self.request)
        self.assertIn("LEDGER_REQUEST_CAP", caught.exception.reasons)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(transport.accounting_snapshot()["attempted_requests"], 1)

    def test_http_failure_is_one_attempt_and_no_scores(self):
        response = HttpResponse(
            status=500,
            content_type="application/json",
            body=b'{"error":"upstream"}',
        )
        transport, fake, ledger = self.build(response=response)
        outcome = self.grade(transport)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "HTTP_STATUS_500")
        self.assertIsNone(outcome.scores)
        self.assertEqual(len(fake.calls), 1)
        accounting = transport.accounting_snapshot()
        self.assertEqual(accounting["attempted_requests"], 1)
        self.assertEqual(accounting["settled_cost_usd"], accounting["estimated_cost_usd"])
        self.assertEqual(accounting["ledger_spent_usd"], accounting["estimated_cost_usd"])
        self.assertTrue(accounting["attempts"][0]["billed_unknown"])
        self.assertTrue(accounting["consistent"])

    def test_malformed_envelope_is_fail_closed(self):
        transport, fake, _ledger = self.build(
            response=HttpResponse(
                status=200,
                content_type="application/json",
                body=b"not-json",
            )
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "RESPONSE_NOT_JSON")
        self.assertEqual(len(fake.calls), 1)

    def test_malformed_judge_content_is_invalid_without_scores(self):
        transport, fake, _ledger = self.build(
            response=response_envelope('{"item_id": "x"')
        )
        outcome = self.grade(transport)
        self.assertEqual(outcome.status, "invalid")
        self.assertEqual(outcome.error_code, "CONTRACT_NOT_JSON")
        self.assertIsNone(outcome.scores)
        self.assertEqual(len(fake.calls), 1)
        self.assertIsNotNone(transport.attempts[0].content_sha256)

    def test_model_mismatch_fails_closed(self):
        transport, fake, _ledger = self.build(
            response=response_envelope(self.valid_content, model="other/model")
        )
        outcome = self.grade(transport)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "MODEL_MISMATCH")
        self.assertIsNone(outcome.scores)
        self.assertEqual(len(fake.calls), 1)
        accounting = transport.accounting_snapshot()
        self.assertEqual(accounting["attempts"][0]["model_match"], False)
        self.assertEqual(accounting["settled_cost_usd"], "0.000200")
        self.assertTrue(accounting["consistent"])

    def test_missing_usage_fails_closed(self):
        transport, fake, _ledger = self.build(
            response=response_envelope(self.valid_content, include_usage=False)
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "USAGE_MISSING")
        self.assertEqual(len(fake.calls), 1)
        accounting = transport.accounting_snapshot()
        self.assertTrue(accounting["attempts"][0]["billed_unknown"])
        self.assertTrue(accounting["consistent"])

    def test_cost_mismatch_fails_closed(self):
        transport, _fake, _ledger = self.build(
            response=response_envelope(self.valid_content, cost="9.990000")
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "COST_MISMATCH")

    def test_timeout_is_one_attempt_and_no_scores(self):
        transport, fake, _ledger = self.build(error=TimeoutError("slow"))
        outcome = self.grade(transport)
        self.assertEqual(outcome.status, "error")
        self.assertEqual(outcome.error_code, "TRANSPORT_TIMEOUT")
        self.assertIsNone(outcome.scores)
        self.assertEqual(len(fake.calls), 1)
        accounting = transport.accounting_snapshot()
        self.assertEqual(accounting["attempted_requests"], 1)
        self.assertTrue(accounting["attempts"][0]["billed_unknown"])
        self.assertTrue(accounting["consistent"])

    def test_client_exception_never_leaks_the_key(self):
        transport, fake, _ledger = self.build(
            error=OSError(f"connection failed for token {KEY}")
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "HTTP_CLIENT_ERROR")
        self.assertNotIn(KEY, str(caught.exception))
        self.assertNotIn(KEY, caught.exception.detail)
        self.assertNotIn(KEY, json.dumps(transport.accounting_snapshot()))
        self.assertEqual(len(fake.calls), 1)

    def test_redirect_status_is_not_followed(self):
        transport, fake, _ledger = self.build(
            response=HttpResponse(
                status=302,
                content_type="text/html",
                body=b"https://elsewhere.invalid/",
            )
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "HTTP_STATUS_302")
        self.assertEqual(len(fake.calls), 1)

    def test_response_truncation_is_fail_closed(self):
        response = response_envelope(self.valid_content)
        envelope = json.loads(response.body)
        envelope["choices"][0]["finish_reason"] = "length"
        transport, _fake, _ledger = self.build(
            response=HttpResponse(
                status=200,
                content_type="application/json",
                body=json.dumps(envelope).encode("utf-8"),
            )
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "RESPONSE_TRUNCATED")

    def test_concurrent_call_is_rejected(self):
        entered = threading.Event()
        release = threading.Event()

        class BlockingClient(FakeHttpClient):
            def post(self, *, service, headers, body, timeout_seconds):
                entered.set()
                release.wait(2)
                return response_envelope(self_content)

        self_content = self.valid_content
        budget = confirmed_budget()
        gate_result = gate(budget, "live")
        ledger = Ledger(gate_result)
        transport = OpenRouterTransport(
            api_key=read_api_key_from_env({"OPENROUTER_API_KEY": KEY}),
            catalog=parse_catalog(catalog_document()),
            model_id=MODEL_ID,
            ledger=ledger,
            max_output_tokens=500,
            timeout_seconds=5.0,
            http_client=BlockingClient(),
        )
        errors = []

        def first_call():
            try:
                transport.complete(self.request)
            except Exception as exc:  # noqa: BLE001 - test observer
                errors.append(exc)

        thread = threading.Thread(target=first_call)
        thread.start()
        self.assertTrue(entered.wait(2))
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "CONCURRENCY_VIOLATION")
        release.set()
        thread.join(2)
        self.assertEqual(errors, [])
        self.assertEqual(ledger.requests, 1)

    def test_request_limit_blocks_before_reservation(self):
        transport, fake, ledger = self.build(
            response=response_envelope(self.valid_content),
            max_output_tokens=100,
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(self.request)
        self.assertEqual(caught.exception.code, "REQUEST_LIMIT")
        self.assertEqual(fake.calls, [])
        self.assertEqual(ledger.requests, 0)

    def test_https_client_is_pinned_and_discards_headers(self):
        response = mock.Mock()
        response.status = 200
        response.getheader.return_value = "application/json"
        response.read.return_value = b"{}"
        connection = mock.Mock()
        connection.getresponse.return_value = response
        with mock.patch.object(
            transport_module.http.client,
            "HTTPSConnection",
            return_value=connection,
        ) as connection_class:
            client = HttpsJsonClient()
            result = client.post(
                service=ServicePin(**SERVICE_PIN),
                headers={"Authorization": f"Bearer {KEY}"},
                body=b"{}",
                timeout_seconds=5,
            )
        args, kwargs = connection_class.call_args
        self.assertEqual(args[0], "openrouter.ai")
        self.assertEqual(args[1], 443)
        self.assertEqual(kwargs["timeout"], 5.0)
        self.assertIn("context", kwargs)
        connection.request.assert_called_once()
        self.assertEqual(connection.request.call_args.args[0], "POST")
        self.assertEqual(connection.request.call_args.args[1], "/api/v1/chat/completions")
        response.getheaders.assert_not_called()
        self.assertFalse(hasattr(result, "headers"))
        self.assertEqual(result.body, b"{}")

    def test_key_wrapper_is_redacted(self):
        key = read_api_key_from_env({"OPENROUTER_API_KEY": KEY})
        self.assertEqual(repr(key), "ApiKey(<redacted>)")
        self.assertEqual(str(key), "ApiKey(<redacted>)")
        self.assertNotIn(KEY, repr(key))
        self.assertNotIn(KEY, str(key))

    def test_missing_key_is_fail_closed_and_key_free(self):
        with self.assertRaises(Exception) as caught:
            read_api_key_from_env({})
        self.assertEqual(getattr(caught.exception, "code", None), "API_KEY_MISSING")
        self.assertIn("OPENROUTER_API_KEY", str(caught.exception))
        self.assertNotIn("Authorization", str(caught.exception))

    def test_wrong_env_name_is_not_read(self):
        with self.assertRaises(Exception) as caught:
            read_api_key_from_env({"OPENROUTER_KEY": KEY})
        self.assertEqual(getattr(caught.exception, "code", None), "API_KEY_MISSING")

    def test_default_judge_model_constant_is_stub_only(self):
        # The helpers still use a stub name for the local stub tests; this
        # transport test must never accidentally use it as a live pin.
        self.assertEqual(JUDGE_MODEL, "stub/local-judge-a")

    def test_tampered_wire_request_is_not_sent(self):
        transport, fake, ledger = self.build(
            response=response_envelope(self.valid_content)
        )
        tampered = replace(
            self.request,
            messages=(
                self.request.messages[0],
                {"role": "user", "content": "{}"},
            ),
        )
        with self.assertRaises(TransportError) as caught:
            transport.complete(tampered)
        self.assertEqual(caught.exception.code, "REQUEST_SHAPE")
        self.assertEqual(fake.calls, [])
        self.assertEqual(ledger.requests, 0)

    def test_non_finite_timeout_is_rejected(self):
        with self.assertRaises(ValueError):
            self.build(
                response=response_envelope(self.valid_content),
                timeout_seconds=float("nan"),
            )


    def test_transport_refuses_a_model_not_in_the_catalog(self):
        budget = confirmed_budget()
        ledger = Ledger(gate(budget, "live"))
        with self.assertRaises(CatalogBlocked):
            OpenRouterTransport(
                api_key=read_api_key_from_env({"OPENROUTER_API_KEY": KEY}),
                catalog=parse_catalog(catalog_document()),
                model_id="other/model",
                ledger=ledger,
                max_output_tokens=500,
                timeout_seconds=5.0,
                http_client=FakeHttpClient(response=response_envelope(self.valid_content)),
            )



if __name__ == "__main__":
    unittest.main()
