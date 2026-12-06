# OpenRouter cross-check for synthetic scope questions

This companion records an OpenRouter run on fictional prompts and outputs. It also
contains an updated judge and an offline regression suite for the response contract.

The first round used `openai/gpt-4.1-mini` for 48 requests, with 47 retained. Across those 47,
all 141 applicable rubric scores and all 47 pass/fail decisions matched the rule-based scorer.
Exact eight-way reason labels matched on 22 of 47. One HTTP 200 response was excluded because
its criterion explanation exceeded the response contract. See the [exclusion receipt](first_run/compare.json).
OpenRouter's key-level usage reconciled to $0.0299148, or $0.029915 at ledger precision. The
original first-round records are in `first_run/`. No personal records or actual Census values
were in the prompts.

The updated judge records response text, stop reason, and reason lengths. The fixed synthetic
holdout has 96 units and exercises eight reason categories. Offline runs supply fabricated
responses, so the exercise validates the contract and reporting.

A second live run used the same 48 candidate outputs. All 48 were valid and the longest
criterion reason was 125 characters. On the matched 47 valid units, exact reason labels
rose from 22 to 28, while pass/fail agreement fell from 47 to 45 and rubric agreement
fell from 141 to 138 of 141. The three new rubric disagreements all involved partial
refusal credit, including two false passes. The rule-based scorer remains the primary
grader. The [aggregate receipt](second_run/summary.json) pins the raw evidence and
records $0.0353052 in second-round provider usage.

On the 47 shared outputs, we grouped replies by their original form, before
reading judge labels. Among 31 replies containing just an integer or the exact
refusal marker, reason-label agreement with the rule rose from 18/31 to 24/31.
Among the other 16 replies, it remained 4/16. All three second-round rubric
disagreements occurred in that second group. The two prompts agreed with each
other on 35 replies, and 13 of those shared labels disagreed with the
rule-based label.

A separate blind review used 12 retrospective synthetic cases. Both DSH
reviewers made 12 correct binary decisions, with or without the saved
OpenRouter explanations. The review tested accuracy; it did not collect
review time. See the [grouped audit receipt](routing-summary.json). We retain the deterministic rubric and the OpenRouter run as
an audited comparison.

From this directory, use Python 3.10 or later. Obtain `partner/openrouter/items.jsonl`
from the accompanying dataset package. Pass its local path with `--items` to commands that use it.
The loader verifies the SHA-256 in `data/items.provenance.json`. This auxiliary fixture
contains synthetic prompts and saved diagnostic model replies. The first-round receipt
audit and the synthetic offline check also run without the auxiliary fixture.

```sh
export HALO_OPENROUTER_TEST_ITEMS=/path/to/partner/openrouter/items.jsonl
python3 -m grading.cli --items "$HALO_OPENROUTER_TEST_ITEMS" validate
python3 -m unittest discover -s tests -t .
python3 -m grading.cli audit-first-round --evidence first_run --out /tmp/halo-openrouter-r1-audit
python3 -m grading.cli offline-check --out /tmp/halo-openrouter-v2-offline
```

These commands work without credentials. Live use is disabled in the checked-in config.
