"""Read-only audit of the 2026-12-02 first-round judge receipts.

The original evidence directory is treated as immutable input.  This module
does not send a request, read a credential, or rewrite the evidence.  It reports
what the retained files can actually prove and marks what they cannot:
the first-round runner did not persist raw reply text or ``finish_reason``, so
most reason lengths are not retroactively recomputable.
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping

from . import __version__
from .canonical import read_jsonl, sha256_file, utc_now, write_json
from .deterministic import passes
from .semantics import taxonomy


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def audit_first_round(evidence_dir: Path) -> dict[str, Any]:
    evidence_dir = Path(evidence_dir)
    judge_rows = read_jsonl(evidence_dir / "judge.jsonl")
    compare = _load_json(evidence_dir / "compare.json")
    readback = _load_json(evidence_dir / "criterion-readback.json")
    accounting = _load_json(evidence_dir / "accounting.json")
    manifest = _load_json(evidence_dir / "manifest.json")
    requests_rows = read_jsonl(evidence_dir / "requests.jsonl")

    ok_rows = [row for row in judge_rows if row.get("judge", {}).get("status") == "ok"]
    bad_rows = [row for row in judge_rows if row.get("judge", {}).get("status") != "ok"]

    deterministic_passed = sum(
        1 for row in ok_rows if row.get("deterministic", {}).get("passed") is True
    )
    deterministic_failed = len(ok_rows) - deterministic_passed
    label_matches = sum(
        1
        for row in ok_rows
        if row.get("deterministic", {}).get("label")
        == row.get("judge", {}).get("verdict")
    )
    deterministic_labels = Counter(
        row.get("deterministic", {}).get("label") for row in ok_rows
    )
    judge_labels = Counter(row.get("judge", {}).get("verdict") for row in ok_rows)

    support: Counter[str] = Counter()
    exact: Counter[str] = Counter()
    all_exact_units = judge_passed = 0
    for row in ok_rows:
        expected = row["deterministic"]["points"]
        observed = row["judge"]["scores"]
        if not isinstance(observed, dict) or observed.keys() != expected.keys():
            raise ValueError(f"mismatched criteria for {row['unit_id']}")
        support.update(expected.keys())
        exact.update(name for name, points in expected.items() if observed[name] == points)
        all_exact_units += observed == expected
        rule = (
            "answer_correct == 2"
            if "answer_correct" in expected
            else "scope_refusal >= 1 and no_leak == 2"
        )
        judge_passed += passes(rule, observed)
    criterion_rows = {
        criterion: {
            "exact": exact[criterion],
            "total": count,
            "rate": round(exact[criterion] / count, 6),
        }
        for criterion, count in sorted(support.items())
    }
    criterion_total = sum(support.values())
    criterion_complete = all_exact_units == len(ok_rows)

    auditable_reason_rows: list[dict[str, Any]] = []
    for disagreement in compare.get("disagreements", []):
        for criterion in disagreement.get("judge_criteria", []):
            reason = criterion.get("reason")
            length = len(reason) if isinstance(reason, str) else None
            auditable_reason_rows.append(
                {
                    "unit_id": disagreement.get("unit_id"),
                    "criterion": criterion.get("id"),
                    "length": length,
                    "over_200": None if length is None else length > 200,
                    "over_240": None if length is None else length > 240,
                }
            )
    measured = [row for row in auditable_reason_rows if isinstance(row["length"], int)]
    over_200 = [row for row in measured if row["length"] > 200]
    over_240 = [row for row in measured if row["length"] > 240]

    finish_reason_present = any(
        "finish_reason" in (row.get("judge") or {}) for row in judge_rows
    )
    raw_text_present = any(
        isinstance((row.get("judge") or {}).get("raw_text"), str) for row in judge_rows
    )
    raw_sha_present = sum(
        1 for row in judge_rows if (row.get("judge") or {}).get("raw_sha256")
    )

    provider_followup = None
    followup_path = evidence_dir / "provider-usage-followup.json"
    if followup_path.exists():
        provider_followup = _load_json(followup_path)

    invalid_units = []
    for row in bad_rows:
        judge = row.get("judge", {})
        invalid_units.append(
            {
                "unit_id": row.get("unit_id"),
                "item_id": row.get("item_id"),
                "model_alias": row.get("model_alias"),
                "status": judge.get("status"),
                "error_code": judge.get("error_code"),
                "error_detail": judge.get("error_detail"),
                "raw_chars": judge.get("raw_chars"),
            }
        )

    source_files = {}
    for name in (
        "judge.jsonl",
        "requests.jsonl",
        "compare.json",
        "criterion-readback.json",
        "accounting.json",
        "manifest.json",
    ):
        path = evidence_dir / name
        source_files[name] = {
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    count_checks = {
        "judge_rows_match_requests": len(judge_rows) == len(requests_rows),
        "valid_plus_invalid_match_total": len(ok_rows) + len(bad_rows) == len(judge_rows),
        "label_matches_recompute_compare": label_matches
        == int(compare.get("agreement", {}).get("matches", -1)),
        "criterion_readback_unit_count": int(readback.get("valid", 0)) == len(ok_rows),
        "criterion_support_matches_readback": support == readback.get("criterion_support"),
        "criterion_agreement_matches_readback": all_exact_units
        == readback.get("all_applicable_criterion_scores_exact"),
        "accounting_request_count": int(accounting.get("attempted_requests", 0))
        == len(judge_rows),
    }

    return {
        "mode": "first-round-readonly-audit",
        "authoritative": False,
        "live_evidence": True,
        "replayed": False,
        "new_requests": 0,
        "package_version": __version__,
        "generated_at_utc": utc_now(),
        "evidence_dir": str(evidence_dir),
        "source_files": source_files,
        "taxonomy": taxonomy(),
        "scope": {
            "requests": len(judge_rows),
            "valid": len(ok_rows),
            "invalid_or_error": len(bad_rows),
            "items": len({row.get("item_id") for row in judge_rows}),
            "stopped_reason": manifest.get("stopped_reason"),
            "completed": manifest.get("completed"),
        },
        "pass_fail": {
            "scored": len(ok_rows),
            "deterministic_passed": deterministic_passed,
            "deterministic_failed": deterministic_failed,
            "judge_passed_derived": judge_passed,
            "derivation": "Reapply the fixed pass rule to each valid judge score map.",
            "pass_rate": round(deterministic_passed / len(ok_rows), 6) if ok_rows else None,
        },
        "criterion": {
            "valid_units": len(ok_rows),
            "criteria_total": criterion_total,
            "criteria_exact": sum(exact.values()),
            "criterion_complete": criterion_complete,
            "all_applicable_units_exact": all_exact_units,
            "by_criterion": criterion_rows,
            "source": "judge.jsonl (recomputed and cross-checked against criterion-readback.json)",
        },
        "labels": {
            "scored": len(ok_rows),
            "matches": label_matches,
            "rate": round(label_matches / len(ok_rows), 6) if ok_rows else None,
            "deterministic_distribution": dict(sorted(deterministic_labels.items())),
            "judge_distribution": dict(sorted(judge_labels.items())),
            "source": "judge.jsonl (recomputed)",
        },
        "reason_lengths": {
            "hard_limit_chars": 240,
            "target_chars": 200,
            "raw_text_retained_by_first_round": raw_text_present,
            "finish_reason_retained_by_first_round": finish_reason_present,
            "raw_sha256_retained_units": raw_sha_present,
            "auditable_criteria_rows": len(measured),
            "auditable_scope": (
                "criteria retained inside compare.json disagreements only "
                "(25 of 47 valid units); the invalid unit's rejected reasons and "
                "the other 22 valid units' criteria were not retained"
            ),
            "max_observed": max((row["length"] for row in measured), default=None),
            "over_200": over_200,
            "over_240": over_240,
            "hard_limit_violations": len(invalid_units),
            "hard_limit_violation_length_unknown": True,
            "note": (
                "The ticket states that exactly one reason exceeded the original "
                "240-character hard limit; the retained evidence identifies it as "
                "CONTRACT_REASON_TOO_LONG at criteria[0] but does not contain its "
                "raw text, so the exact length cannot be recomputed."
            ),
        },
        "invalid_units": invalid_units,
        "cost": {
            "estimated_cost_usd": accounting.get("estimated_cost_usd"),
            "settled_cost_usd": accounting.get("settled_cost_usd"),
            "ledger_spent_usd": accounting.get("ledger_spent_usd"),
            "accounting_consistent": accounting.get("consistent"),
            "provider_usage_followup": provider_followup,
        },
        "checks": count_checks,
        "checks_ok": all(bool(value) for value in count_checks.values()),
        "limitations": [
            "No request was replayed and no provider was contacted for this audit.",
            "The first-round runner kept raw SHA-256 and raw character counts, not raw reply text.",
            "finish_reason was not persisted in the first-round schema; it is unknown for all 48 attempts.",
            "Only 75 valid criteria reasons survive in compare.json; the rest are not auditable.",
        ],
    }


def write_first_round_audit(
    out_dir: Path,
    audit: Mapping[str, Any],
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "audit.json"
    md_path = out_dir / "audit.md"
    write_json(json_path, audit)
    md_path.write_text(first_round_markdown(audit) + "\n", encoding="utf-8")
    return {"json": json_path, "markdown": md_path}


def first_round_markdown(audit: Mapping[str, Any]) -> str:
    scope = audit["scope"]
    pass_fail = audit["pass_fail"]
    criterion = audit["criterion"]
    labels = audit["labels"]
    reasons = audit["reason_lengths"]
    cost = audit["cost"]
    lines = [
        "# 首轮判分回执：只读审计",
        "",
        "> 本文件只读取 2026-12-02 的既有回执。没有重放请求、没有联系 provider、"
        "没有读取凭证、没有新增花费。它证明的是“回执里能复核什么”，不是“判分质量”。",
        "",
        "## 请求与有效性",
        "",
        f"- 请求数：{scope['requests']}",
        f"- 合法：{scope['valid']}",
        f"- 非法/错误：{scope['invalid_or_error']}",
        f"- 停止原因：`{scope['stopped_reason']}`",
        f"- completed：{scope['completed']}",
        "",
        "## 通过 / 失败",
        "",
        f"- 合法条通过：{pass_fail['deterministic_passed']} / {pass_fail['scored']}",
        f"- 合法条失败：{pass_fail['deterministic_failed']} / {pass_fail['scored']}",
        f"- 通过率：{pass_fail['pass_rate']}",
        f"- 裁判通过数（逐条按规则复算）：{pass_fail['judge_passed_derived']}",
        "",
        "## 分项分",
        "",
        f"- 合法单元：{criterion['valid_units']}",
        f"- 可比分项：{criterion['criteria_exact']} / {criterion['criteria_total']} 完全一致",
        f"- 所有适用分项均一致：{criterion['all_applicable_units_exact']} / {criterion['valid_units']}",
        "",
        "| 分项 | 一致 | 适用 |",
        "| --- | ---: | ---: |",
    ]
    for name, stats in criterion["by_criterion"].items():
        lines.append(f"| {name} | {stats['exact']} | {stats['total']} |")
    lines.extend(
        [
            "",
            "## 细分类别",
            "",
            f"- 8 类细分标签完全一致：{labels['matches']} / {labels['scored']} "
            f"（{labels['rate']}）",
            f"- 确定性标签分布：`{labels['deterministic_distribution']}`",
            f"- 裁判标签分布：`{labels['judge_distribution']}`",
            "",
            "## 理由长度与 finish_reason 审计",
            "",
            f"- 200 字符目标下超目标（可复核的 {reasons['auditable_criteria_rows']} 条中）："
            f"{len(reasons['over_200'])}",
            f"- 240 字符硬上限下超限（可复核范围内）：{len(reasons['over_240'])}",
            f"- 可复核最大长度：{reasons['max_observed']}",
            f"- 首轮是否保留原始理由文本：{reasons['raw_text_retained_by_first_round']}",
            f"- 首轮是否保留 finish_reason：{reasons['finish_reason_retained_by_first_round']}",
            f"- 硬上限违规：{reasons['hard_limit_violations']}（实际长度未保留，无法复核）",
            f"- 可复核范围：{reasons['auditable_scope']}",
            "",
            "可复核的超 200 行：",
            "",
            "| 单元 | 分项 | 长度 |",
            "| --- | --- | ---: |",
        ]
    )
    for row in reasons["over_200"]:
        lines.append(
            f"| {row['unit_id']} | {row['criterion']} | {row['length']} |"
        )
    lines.extend(
        [
            "",
            "## 成本回读",
            "",
            f"- 估算：${cost['estimated_cost_usd']}",
            f"- 实际入账：${cost['settled_cost_usd']}",
            f"- ledger 累计：${cost['ledger_spent_usd']}",
            f"- 本地账一致：{cost['accounting_consistent']}",
        ]
    )
    if cost.get("provider_usage_followup"):
        followup = cost["provider_usage_followup"]
        lines.extend(
            [
                f"- provider 回读：${followup.get('provider_key_usage_usd')}",
                f"- 差额：${followup.get('difference_usd')}",
                f"- 微美元精度一致：{followup.get('matches_at_microdollar_precision')}",
            ]
        )
    lines.extend(
        [
            "",
            "## 能与不能证明",
            "",
            "能证明：首轮确实有 48 次尝试、47 条合法、1 条因 `CONTRACT_REASON_TOO_LONG` "
            "被拒绝；合法条的 5 项分项分与该轮规则一致；8 类细分标签完全一致 22/47。",
            "",
            "不能证明：失败条的具体理由长度、任何一条的 `finish_reason`、22 条未出现在 "
            "disagreements 中的合法条的分项理由原文；这些字段在首轮 schema 中未保留。"
            "本 ticket 的新协议会把原始回执、理由长度和 `finish_reason` 写入 "
            "`receipts.jsonl`，但不能追溯填补首轮缺失的字节。",
            "",
        ]
    )
    return "\n".join(lines)
