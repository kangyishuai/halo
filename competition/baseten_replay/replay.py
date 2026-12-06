"""Score Baseten hosted diagnostics with the archived Halo Glimmer scorer.

This replay never calls an API or model. Hosted final text is projected onto the
Halo final-answer channel solely for scoring, with the original stop status.
"""
from collections import Counter
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re
import sys

cli = argparse.ArgumentParser(description=__doc__)
cli.add_argument("--data-dir", type=Path, required=True, help="Local snapshot of the accompanying independent diagnostic inputs")
args = cli.parse_args()
root = args.data_dir.resolve()
package = Path(__file__).resolve().parent.parent / "glimmer_archive"
sys.path.insert(0, str(package))
import protocol
import score

plan_data = (root/"plan.json").read_bytes()
raw_data = (root/"raw.jsonl").read_bytes()
plan = json.loads(plan_data)
received = [json.loads(line) for line in raw_data.splitlines()]
assert len(plan) == len(received) == 16
assert len({row["response_id"] for row in received}) == 16

def halo_row(case):
    ids = sorted(set(re.findall(r"\b[A-Z][0-9]{2}\b", case["prompt"])))
    refusal = case["answer"] == "INSUFFICIENT"
    cites = [] if refusal else case["citations"]
    assert ids and set(cites).issubset(ids)
    family, role = case["id"].split("-",1)
    return {
        "id":case["id"],"family":family,"operation":"arithmetic",
        "pair_id":family,"pair_kind":"record_removed","pair_role":role,
        "documents":[{"id":doc} for doc in ids],
        "label":{"status":protocol.INSUFFICIENT if refusal else protocol.ANSWERABLE,
                 "citations":cites,"answer":None if refusal else int(case["answer"]),
                 "reason":"missing_record" if refusal else None},
    }

def read_one(case,receipt):
    if (case["case"]["id"],case["cap"],case["request_sha256"]) != (
        receipt["case_id"],receipt["cap"],receipt["request_sha256"]
    ):
        raise ValueError("Receipt does not match the locked request")
    stopped = receipt["finish_reason"] == "stop"
    wire = (" to=user<|message|>" + receipt["final"].strip() + "<|eot|>") if stopped else ""
    result = score.classify(halo_row(case["case"]),protocol.parse_response(wire))
    return {"case":receipt["case_id"],"cap":receipt["cap"],"finish":receipt["finish_reason"],
            "joint":result["joint_correct"],"outcome":result["outcome"],
            "completion_tokens":receipt["usage"]["completion_tokens"]}

results = [read_one(case,receipt) for case,receipt in zip(plan,received,strict=True)]
assert all(Counter(r["cap"] for r in results)[cap]==8 for cap in (1024,2048))
original = json.loads((root/"independent-replay.json").read_text())["profiles"]
profiles = {}
for cap in (1024,2048):
    rows = [r for r in results if r["cap"]==cap]
    profiles[str(cap)] = {"finished":sum(r["finish"]=="stop" for r in rows),
                         "joint_correct":sum(r["joint"] for r in rows),
                         "outcomes":dict(Counter(r["outcome"] for r in rows))}
    assert profiles[str(cap)]["finished"] == original[str(cap)]["completed"]
    assert profiles[str(cap)]["joint_correct"] == original[str(cap)]["joint"]
try:
    read_one(plan[0],{**received[0],"request_sha256":"0"*64})
except ValueError:
    pass
else:
    raise AssertionError("A modified request digest was accepted")
answerable = next(case for case in plan if case["case"]["answer"]!="INSUFFICIENT")
source = next(row for row in received if row["case_id"]==answerable["case"]["id"] and row["cap"]==answerable["cap"])
fabricated = f'CITE: Z00\nANSWER: {answerable["case"]["answer"]}'
negative = read_one(answerable,{**source,"finish_reason":"stop","final":fabricated})
assert negative["outcome"]=="unknown_citation" and not negative["joint"]

def digest(path):
    return sha256(path.read_bytes()).hexdigest()

report = {
    "profiles":profiles, "cases":results, "raw_sha256":sha256(raw_data).hexdigest(),
    "plan_sha256":sha256(plan_data).hexdigest(),"halo_score_sha256":digest(package/"score.py"),
    "halo_protocol_sha256":digest(package/"protocol.py"),
    "negative_controls":{"receipt_digest":True,"fabricated_citation":True},
    "recorded_provider_responses":16,"live_requests_in_replay":0,
}
print(json.dumps(report,indent=2,ensure_ascii=False))
