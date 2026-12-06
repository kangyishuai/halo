#!/usr/bin/env bash
set -euo pipefail

mode=${1:-score}
if (( $# )); then
    shift
fi
case "$mode" in
    train|score) ;;
    *) printf 'Expected train or score, got %s\n' "$mode" >&2; exit 2 ;;
esac

entry=competition/evidence_qa
scratch=$(mktemp -d)
trap 'rm -r -- "$scratch"' EXIT
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACEHUB_API_TOKEN
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
python "$entry/generate.py" --out-dir "$scratch/data" >&2

if [[ "$mode" == train ]]; then
    python scripts/training/sft.py "$entry/sft/nemotron-3.5-lightning-evidence-qa-60.yaml" \
        "--dataset=$scratch/data/train.jsonl" --report_to=none "$@"
    exit
fi

args=(--arm base)
if [[ -n "${ADAPTER:-}" && -n "${ADAPTER_REPO:-}${ADAPTER_REVISION:-}" ]]; then
    printf 'Choose a local adapter or a pinned public adapter\n' >&2
    exit 2
elif [[ -n "${ADAPTER:-}" ]]; then
    args=(--arm adapter --adapter-dir "$ADAPTER")
elif [[ -n "${ADAPTER_REPO:-}${ADAPTER_REVISION:-}" ]]; then
    args=(--arm adapter --adapter-repo "${ADAPTER_REPO:-}" --adapter-revision "${ADAPTER_REVISION:-}")
fi
result=${OUT:-${TMPDIR:-/tmp}/halo-nemotron-score-$BASHPID-$RANDOM}
python "$entry/replay.py" --data-dir "$scratch/data" --seed "${SEED:-20261210}" \
    --out "$result" "${args[@]}" "$@"
