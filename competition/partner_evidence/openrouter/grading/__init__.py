"""Local, network-free preparation for independent cross-model grading.

The package prepares and validates a grading run, exercises the full format
with a deterministic local stub, and ships one explicit-invocation OpenRouter
HTTPS transport.  It also carries a fixed-seed eight-class holdout and an
offline fake-response validator, neither of which sends a request.  The
transport reads the one environment API key only after every model/catalog/bill
gate has passed, never retries, and refuses every fallback or redirect.  The
checked-in catalog and pre-run bill are deliberately unconfirmed, so no live
request is sent by the default commands.

Read ``README.md`` and ``SAFETY.md`` before changing anything here.
"""

from __future__ import annotations

__version__ = "1.2.0"
CONTRACT_VERSION = "1.1"
RUBRIC_VERSION = "rubric-1"
