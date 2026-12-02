"""A800 inference pre-screen for the 52.8 GB BF16 checkpoint.

The default run prints the gate and loads nothing. ``--execute`` loads the official transformers path, records the
memory left after the weights and one generated turn, and exits non-zero on a threshold miss. It is a load and
memory gate, not a quality score, and it never downloads: ``--local-files-only`` is always set.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "competition"))

from ft_common import PANEL, load_jsonl, load_prereg, sha256_text

GIB = 1024**3


def plan() -> dict[str, Any]:
    prereg = load_prereg()
    gate = prereg["gates"]["a800_inference_prescreen"]
    text = PANEL.read_text(encoding="utf-8")
    rows = load_jsonl(PANEL)
    if sha256_text(text) != prereg["panel"]["sha256"]:
        raise SystemExit("the dev panel digest differs from the lock; run the preflight first")
    if len(rows) < gate["limit"]:
        raise SystemExit(f"the panel holds {len(rows)} rows, fewer than the {gate['limit']} the gate needs")
    return {
        "gate": gate,
        "panel": {"path": str(PANEL), "sha256": prereg["panel"]["sha256"], "rows": len(rows)},
        "device": "cuda:0",
        "dtype": "bfloat16",
        "local_files_only": True,
        "one_row": True,
        "loads_model": False,
        "execute": False,
        "note": "Pass --execute to load the model and measure memory on the A800.",
    }


def _gib(value: int | float) -> float:
    return round(float(value) / GIB, 3)


def execute(output: Path) -> dict[str, Any]:
    prereg = load_prereg()
    gate = prereg["gates"]["a800_inference_prescreen"]
    if sha256_text(PANEL.read_text(encoding="utf-8")) != prereg["panel"]["sha256"]:
        raise SystemExit("the dev panel digest differs from the lock; run the preflight first")
    rows = load_jsonl(PANEL)
    row = rows[0]

    import torch  # noqa: PLC0415
    from tool_tables.local_inference import InferenceError, OfficialBackend  # noqa: PLC0415

    if not torch.cuda.is_available():
        raise SystemExit("no CUDA device is visible; the A800 gate needs one")
    properties = torch.cuda.get_device_properties(0)
    name = str(properties.name)
    total_bytes = int(properties.total_memory)
    total_gib = total_bytes / GIB

    errors: list[str] = []
    if "A800" not in name.upper():
        errors.append(f"device {name!r} is not an A800")
    if total_gib < gate["min_total_memory_gib"]:
        errors.append(
            f"{name} offers {total_gib:.1f} GiB, below the {gate['min_total_memory_gib']} GiB the 52.8 GB BF16 "
            f"weights need with headroom; an A800 40GB cannot pass"
        )

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    backend = None
    result: dict[str, Any] = {
        "gate": gate,
        "device_name": name,
        "total_memory_gib": _gib(total_bytes),
        "panel_sha256": prereg["panel"]["sha256"],
        "row_id": row.get("id"),
        "loads_model": True,
        "execute": True,
        "errors": errors,
        "ok": False,
    }
    try:
        backend = OfficialBackend(adapter=None, device="cuda:0", local_files_only=True)
        free_after_load, total_after_load = torch.cuda.mem_get_info()
        allocated_after_load = torch.cuda.memory_allocated()
        messages = row.get("messages")
        tools = row.get("tools")
        if not isinstance(messages, list) or not isinstance(tools, list):
            raise InferenceError(f"panel row {row.get('id')} carries no messages or tools")
        if len(messages) < 2:
            raise InferenceError(f"panel row {row.get('id')} carries fewer than two starting messages")
        turn = backend.complete(messages[:2], tools)
        peak_allocated = torch.cuda.max_memory_allocated()
        peak_reserved = torch.cuda.max_memory_reserved()
        free_after_generate, _ = torch.cuda.mem_get_info()

        free_after_load_gib = free_after_load / GIB
        peak_allocated_gib = peak_allocated / GIB
        if free_after_load_gib < gate["min_free_after_load_gib"]:
            errors.append(
                f"{free_after_load_gib:.1f} GiB free after load, below the {gate['min_free_after_load_gib']} GiB "
                f"gate"
            )
        if peak_allocated_gib > gate["max_peak_fraction_of_total"] * total_gib:
            errors.append(
                f"peak {peak_allocated_gib:.1f} GiB is above {gate['max_peak_fraction_of_total']:.0%} of "
                f"{total_gib:.1f} GiB"
            )
        result.update(
            {
                "free_after_load_gib": _gib(free_after_load),
                "allocated_after_load_gib": _gib(allocated_after_load),
                "peak_allocated_gib": _gib(peak_allocated),
                "peak_reserved_gib": _gib(peak_reserved),
                "free_after_generate_gib": _gib(free_after_generate),
                "turn_finished": True,
                "turn_content_chars": len(turn.content or ""),
                "turn_tool_calls": len(turn.tool_calls),
                "hit_output_cap": turn.hit_output_cap,
                "errors": errors,
                "ok": not errors,
            }
        )
    except Exception as error:  # a load or generation failure is the gate's answer
        result.update({"turn_finished": False, "exception": f"{type(error).__name__}: {error}", "ok": False})
        if str(error) not in errors:
            errors.append(str(error))
    finally:
        if backend is not None:
            backend.close()

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="load the model and measure; default prints only")
    parser.add_argument("--output", type=Path, default=Path("/tmp/ft-inkling-full-01/a800-gate.json"))
    args = parser.parse_args(argv)

    if not args.execute:
        sys.stdout.write(json.dumps(plan(), indent=2, sort_keys=True) + "\n")
        return
    result = execute(args.output)
    sys.stdout.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if not result.get("ok"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
