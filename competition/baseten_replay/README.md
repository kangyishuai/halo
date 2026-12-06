# Replaying archived Baseten model responses

This supplementary diagnostic checks what changes when the hosted Spark output limit increases. The Glimmer project's Halo scorer checks recorded final answers and citations without calling an external model. The stopped and truncated states come from the original provider output.

Fetch the supplementary dataset snapshot containing the synthetic cases, the 16 recorded responses and the independent replay report. It is separate from the Glimmer training and evaluation data. Run from the repository root.

```sh
python competition/baseten_replay/replay.py --data-dir /path/to/baseten-archive-diagnostic
```

The scorer checks the case, token limit and locked request digest for each response. It rejects invented citation IDs, separates false refusals from truncations and reproduces the joint counts in the included summary. The diagnostic uses the Baseten-hosted base model. It does not score a trained Spark checkpoint or transfer its hosted improvements to Glimmer.
