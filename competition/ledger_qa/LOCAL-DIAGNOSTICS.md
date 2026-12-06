# Ordinary instructions on local MPS

We used 21 IFEval-derived prompts and four authored prompts on local MPS.
Both arms used the fixed Gemma base or checkpoint-60 adapter, BF16 SDPA, and
the same rendered prompts. The replay applied the base generation
configuration's stop tokens 1, 50 and 106.

| Check | Base | Adapter |
| --- | ---: | ---: |
| Strictly correct | 21/25 | 22/25 |
| IFEval-derived prompts correct | 18/21 | 19/21 |
| Authored prompts correct | 3/4 | 3/4 |
| Truncated responses | 3 | 1 |

On the 22 prompts both arms completed, 21 passed on both and one failed on
both. The changes compared with the earlier local run reflect the corrected
stop protocol. The official H100 held-out score remains in the submission
manifest.
