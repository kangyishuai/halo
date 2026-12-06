from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import socket
import tempfile
import unittest
from unittest import mock

from grading import cli
from tests.helpers import ITEMS_PATH, PACKAGE_ROOT

# Network/process modules that must never appear anywhere in the grading code.
# ``transport.py`` is the single reviewed exception for ``http``/``ssl``.
FORBIDDEN_EVERYWHERE = re.compile(
    r"^\s*(?:import|from)\s+"
    r"(urllib|requests|httpx|aiohttp|openai|subprocess|"
    r"ftplib|smtplib|telnetlib|asyncio|webbrowser)\b",
    re.MULTILINE,
)
FORBIDDEN_OUTSIDE_TRANSPORT = re.compile(
    r"^\s*(?:import|from)\s+(socket|ssl|http)\b",
    re.MULTILINE,
)
FORBIDDEN_CAPABILITY_OUTSIDE_TRANSPORT = re.compile(
    r"\b(?:os\.environ|os\.getenv|getenv\s*\(|expanduser\s*\(|Path\.home\s*\(|"
    r"keyring|security\s+find-generic-password|dotenv|\.ssh|id_rsa|"
    r"credentials\.json|\.env\b)"
)
FORBIDDEN_CALL = re.compile(r"\b(?:socket|urllib|openai|subprocess)\s*\.")


class StaticNoNetworkTests(unittest.TestCase):
    def test_only_transport_may_touch_http_ssl_or_env(self):
        offenders = []
        for path in sorted((PACKAGE_ROOT / "grading").glob("*.py")):
            text = path.read_text(encoding="utf-8")
            for match in FORBIDDEN_EVERYWHERE.finditer(text):
                offenders.append(f"{path.name}:{match.group(0).strip()}")
            for match in FORBIDDEN_CALL.finditer(text):
                offenders.append(f"{path.name}:{match.group(0)}")
            if path.name != "transport.py":
                for match in FORBIDDEN_OUTSIDE_TRANSPORT.finditer(text):
                    offenders.append(f"{path.name}:{match.group(0).strip()}")
                for match in FORBIDDEN_CAPABILITY_OUTSIDE_TRANSPORT.finditer(text):
                    offenders.append(f"{path.name}:{match.group(0)}")
        self.assertEqual(offenders, [])

    def test_transport_reads_only_the_one_named_env_key(self):
        text = (PACKAGE_ROOT / "grading" / "transport.py").read_text(encoding="utf-8")
        self.assertIn('API_KEY_ENV = "OPENROUTER_API_KEY"', text)
        self.assertEqual(text.count("os.environ"), 1)
        self.assertNotIn("print(", text)
        self.assertNotIn("logging", text)
        self.assertNotIn("keyring", text)
        # No dynamic env lookup: the only .get call on the environment is the
        # constant API_KEY_ENV in read_api_key_from_env.
        self.assertIn("environ.get(API_KEY_ENV)", text)
        self.assertNotIn("environ.get(", text.replace("environ.get(API_KEY_ENV)", ""))
        self.assertNotIn("getenv", text)

    def test_endpoint_is_pinned_in_one_place(self):
        catalog_text = (PACKAGE_ROOT / "grading" / "catalog.py").read_text(encoding="utf-8")
        self.assertIn('"host": "openrouter.ai"', catalog_text)
        self.assertIn('"path": "/api/v1/chat/completions"', catalog_text)
        self.assertIn('"scheme": "https"', catalog_text)
        transport_text = (PACKAGE_ROOT / "grading" / "transport.py").read_text(encoding="utf-8")
        self.assertNotIn("http://", transport_text)
        self.assertNotIn("Location", transport_text)
        self.assertNotIn("follow_redirect", transport_text)

    def test_no_live_key_name_outside_transport(self):
        for path in sorted((PACKAGE_ROOT / "grading").glob("*.py")):
            if path.name == "transport.py":
                continue
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("OPENROUTER_API_KEY", text, path.name)

    def test_no_credential_or_browser_imports_in_tests_helpers(self):
        text = (PACKAGE_ROOT / "grading" / "cli.py").read_text(encoding="utf-8")
        self.assertNotIn("webbrowser", text)
        self.assertNotIn("subprocess", text)


class RuntimeNoNetworkTests(unittest.TestCase):
    def test_stub_run_does_not_open_a_socket(self):
        def blocked(*args, **kwargs):
            raise AssertionError("network access attempted during local stub run")

        with tempfile.TemporaryDirectory() as temp_dir:
            with mock.patch.object(socket, "socket", side_effect=blocked), mock.patch.object(
                socket, "create_connection", side_effect=blocked
            ):
                buffer = io.StringIO()
                with redirect_stdout(buffer):
                    code = cli.main(["--items", str(ITEMS_PATH), "stub-run", "--out", temp_dir])
            self.assertEqual(code, 0, buffer.getvalue())
            manifest = json.loads((Path(temp_dir) / "manifest.json").read_text(encoding="utf-8"))
            self.assertFalse(manifest["network_used"])
            self.assertFalse(manifest["billed"])
            self.assertFalse(manifest["authoritative"])
            self.assertEqual(manifest["mode"], "local-stub")

    def test_live_run_without_explicit_flags_reads_no_key_and_no_socket(self):
        def blocked(*args, **kwargs):
            raise AssertionError("network access attempted by a refused live run")

        with mock.patch.object(socket, "socket", side_effect=blocked), mock.patch.object(
            socket, "create_connection", side_effect=blocked
        ), mock.patch.object(
            cli,
            "read_api_key_from_env",
            side_effect=AssertionError("key must not be read before explicit send"),
        ):
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                code = cli.main(["live-run"])
        self.assertEqual(code, 20, buffer.getvalue())
        payload = json.loads(buffer.getvalue())
        self.assertTrue(payload["blocked"])


if __name__ == "__main__":
    unittest.main()
