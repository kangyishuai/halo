# Ordinary instructions and transfer

We evaluated the same fixed adapter and base on 21 IFEval-derived prompts and
four additional ordinary instruction prompts on local MPS. The adapter scored
14/21 versus 15/21 for the base on IFEval-derived prompts. Both passed 4/4 on
the additional prompts and each truncated four IFEval-derived outputs. Among
the 17 IFEval-derived prompts completed by both, two passed only on the base
and one passed only on the adapter. The two regressions involve word-count
requirements.

We reran the same ordinary instruction prompts on one H100 with matched inputs
and decoding. Both arms passed 16/21 IFEval-derived prompts and 4/4 additional
prompts. The base truncated four IFEval-derived responses and the adapter
truncated two. Among the 17 IFEval-derived prompts that both completed, the
base passed 16 and the adapter passed 14. The adapter missed two word-count
requirements and one paragraph-count requirement, and recovered one quotation
requirement. This small diagnostic is recorded in [H100-GENERAL.json](H100-GENERAL.json).

We separately used ten synthetic test questions based on previously unseen
official Treasury reports, each under numeric and evidence instructions. The
numeric instructions produced correct refusals on 4/5 for the base and 5/5
for the adapter. Both made 10/10 correct answer-or-refuse decisions under the
evidence instructions. Exact cited evidence sets scored 9/10 for the base and
8/10 for the adapter. The two instructions share the same ten questions.

These local diagnostics accompany the [H100 frozen replay](H100-REPLAY.json).
