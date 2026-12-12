"""Offline audit of a CPU16 tokenization row. Python 3.10+, standard library only."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def check(value, key):
    if not value:
        raise ValueError(f"Failed check: {key}")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def blocks_fingerprint(blocks):
    table = [[key, blocks[key]] for key in sorted(blocks, key=int)]
    check(len(table) == 1 and len(table[0][1]) == 391, "391 blocks")
    return digest(json.dumps(table, separators=(",", ":")).encode())


def audit_files():
    expected = read("sha256.json")
    present = set()
    for path in ROOT.rglob("*"):
        check(not path.is_symlink(), "no symlinks")
        if path.is_file() and "__pycache__" not in path.parts:
            present.add(path.relative_to(ROOT).as_posix())
    check(present == set(expected) | {"sha256.json"}, "file set")
    for name, checksum in expected.items():
        file = (ROOT / name).resolve(strict=True)
        check(file.is_relative_to(ROOT), "relative path")
        check(digest(file.read_bytes()) == checksum, name)


def audit_printed_report(result, rates, ratio, machine):
    """Bind the displayed result block and the readable summary to recomputed rates."""
    payload = (ROOT / "report.txt").read_bytes()
    check(digest(payload) == machine["report_sha256"], "report matches the recorded output")
    report = payload.decode()
    lines = report.splitlines()
    check(
        lines[0] == f"{result['row']}: base {result['base_commit'][:12]}, head {result['head_commit'][:12]}",
        "report version",
    )
    check("CPU only: 16 map workers" in lines[1], "report CPU row")
    (summary,) = [line.split() for line in lines if line.startswith("whole sample")]
    check(summary[2:5] == [f"{rates['base']:,.1f}", f"{rates['head']:,.1f}", f"{ratio:.3f}"], "report table")
    check(f"gain (geometric mean over 1 of 1 points): {ratio:.3f} " in report, "reported multiplier")
    check(f"gain {ratio:.4f} " in report, "reported conditions")
    check(re.findall(r"(?m)^  repeats: (\d+)$", report) == ["3"], "report repeats")
    for key, rate in (("baseline", rates["base"]), ("value", rates["head"])):
        matches = re.findall(rf"(?m)^ +{key}: ([0-9.]+)$", report)
        check(len(matches) == 2 and all(abs(float(v) - rate) < 0.051 for v in matches), "report " + key)


def audit_reference():
    result = read("result.json")
    machine = read("environment.json")
    (point,) = result["points"]
    check(result["points_complete"] and result["launches"] == 8 and result["repeats"] == 3, "launch count")
    check(result["verdict"]["pass"] and not result["verdict"]["failed"], "reference verdict")
    check(result["verdict"]["points_outside_noise"] == 1 and not point["within_noise"], "timing margin")
    check(not result["kit_modified"] and not result["head_changed_during_run"], "unchanged reference")
    check(not result["head"]["modified"] and result["head"]["commit"] == result["head_commit"], "clean tree")
    check(all(v["base"] == v["head"] for v in result["kit"].values()), "reference files")
    check(set(point["checks"]) >= {"batch_digests", "inputs", "cold_launches", "whole_launch"}, "checks")
    check(all(v["pass"] is True for v in point["checks"].values()), "all checks")
    check(machine["dataset"]["rows"] == 100000, "row count")
    check(result["wall_seconds"] >= result["launch_seconds"] > 0, "driver time")
    check("H100" in machine["hardware"] and machine["measurement"] == "CPU", "host")
    check(machine["measured_commit"] == result["head_commit"], "code")
    check(result["row"] == machine["command"].split()[-1], "task")
    check(len(set(result["cpus_pinned"])) == machine["cpu_count"] == 16, "CPU count")
    check(result["row"].endswith("-tokenization-cpu16"), "tokenization reference row")
    switches = ["HALO_ARROW_TEXT_BAKE", "HALO_DIRECT_TEXT_PARQUET", "HALO_OVERLAP_TEXT", "HALO_PARALLEL_PAGES"]
    if machine["track"] == "opt-gemma":
        switches.append("HALO_LOCAL_GEMMA")
    check(machine["command"].split() == [name + "=1" for name in switches] +
          ["python", "scripts/benchmarks/reference/compare.py", "measure", result["row"]], "exact command")
    check(result["gpu_name"] is None and result["world_size"] is None, "CPU-only record")
    check(machine["reference_commit"] == result["base_commit"], "reference revision")
    check(machine["model"] == result["model"], "model and revision")
    check(machine["kit_config"] == result["config"], "measurement recipe")
    check(result["head"]["changes_sha256"] == digest(b""), "clean measured working tree")
    first = read("sample/base-1/recording.json")
    check(result["versions"] == first["versions"], "software versions")
    check(all(machine["versions"][k] == v for k, v in result["versions"].items()), "recorded versions")
    check(result["data_sha256"]["file_sha256"] == first["sample"]["file_sha256"], "raw sample")
    check(machine["illustrative_row"]["tokens"] == first["total_tokens"], "published fit example")
    check(machine["illustrative_row"]["runs"] == 1, "example size")
    check(result["data_sha256"]["text_sha256"] == machine["dataset"]["text_sha256"], "sample text")
    check(result["model"]["revision"] == first["tokenizer"].rstrip("/").split("/")[-1], "tokenizer snapshot")
    fingerprint = blocks_fingerprint(first["batch_digests"])
    check(fingerprint == machine["ordered_id_digest"], "ordered token digest")
    config = (ROOT / "preparation-fineweb-edu.yaml").read_text(encoding="utf-8")
    rates = {}
    print(result["row"])
    for side in ("base", "head"):
        repeats, times, seconds = [], [], []
        for i in range(4):
            key = f"{side}-{i}" if i else f"warm-up-{side}"
            folder = f"sample/{key}"
            data = read(f"{folder}/recording.json")
            launch = read(f"{folder}/launch.json")
            check(launch["outcome"] == "fits", key)
            check(data["mode"] == "tokenization" and data["input_rows"] == data["tokenized_rows"] == 100000, key)
            check(data["halo_commit"] == (result["head_commit"] if side == "head" else None), key + " commit")
            check(data["gpu_name"] is None and data["world_size"] is None, key + " execution")
            check(data["tokenizer"] == first["tokenizer"], key + " model snapshot")
            check(data["workers"] == 16 and data["cpus_pinned"] == result["cpus_pinned"], key + " CPUs")
            for field in ("versions", "total_tokens", "content_sha256", "digest_columns", "tokenizer_sha256"):
                check(data[field] == first[field], key + " " + field)
            check(data["sample"]["file_sha256"] == first["sample"]["file_sha256"], key + " input")
            check(blocks_fingerprint(data["batch_digests"]) == fingerprint, key + " ordered IDs")
            rendered = config
            sample_path = Path(data["sample"]["path"])
            for label, value in {
                "REF_DATA": sample_path,
                "REF_OUTPUT_DIR": sample_path.parents[1] / "output",
                "REF_MODEL_DIR": data["tokenizer"],
            }.items():
                rendered = rendered.replace(
                    "$" + "{" + label + "}", value.as_posix() if isinstance(value, Path) else value
                )
            check(digest(rendered.encode()) == data["config_sha256"], key + " rendered config")
            check(data["tokenizer_backend"] == "hf", key + " configured tokenizer")
            log = (ROOT / folder / "launch.log").read_text(encoding="utf-8", errors="replace")
            for hint in ("using Arrow text bake", "Decoded local text pages in parallel."):
                check((hint in log) == (side == "head"), key + " " + hint)
            active = side == "head" and machine["track"] == "opt-gemma"
            check(("Loaded the validated local Gemma tokenizer in a single parse." in log) == active, key + " loader")
            rate = data["tokens_per_second"]
            check(rate > 0 and math.isfinite(rate), key + " throughput")
            check(abs(data["total_tokens"] / rate - data["tokenize_s"]) < 0.00051, key + " clock")
            check(launch["seconds"] >= data["tokenize_s"] > 0, key + " elapsed")
            if i:
                repeats.append(rate)
                times.append(launch["seconds"])
                seconds.append(data["tokenize_s"])
        rates[side] = median(repeats)
        check(repeats == point[side + "_repeats"], side + " order")
        check(math.isclose(rates[side], point[side + "_rate"], rel_tol=1e-10), side + " rate")
        check(abs(median(times) - point[side + "_launch_seconds"]) < 0.051, side + " process median")
        print(f"{side}: {rates[side]:,.1f} tokens/s | stage {median(seconds):.3f} s | process {median(times):.1f} s")
    ratio = rates["head"] / rates["base"]
    check(math.isclose(ratio, result["verdict"]["gain"], rel_tol=1e-9), "throughput ratio")
    audit_printed_report(result, rates, ratio, machine)
    print(f"Reference throughput ratio {ratio:.4f}x. All eight outputs agree across 391 ordered blocks.")
    return result["head_commit"], first, fingerprint


def audit_team_comparison(head, first, fingerprint):
    comparison = read("independent-host.json")
    check(comparison["head"] == head and comparison["previous"] != head, "independent code")
    check(comparison["previous"] == read("environment.json")["earlier_commit"], "earlier release code")
    check(comparison["preloaded_inputs"] is True, "staged inputs")
    order = [(0, "old"), (0, "new"), (1, "new"), (1, "old"), (2, "old"), (2, "new"), (3, "new"), (3, "old")]
    check([(v["turn"], v["arm"]) for v in comparison["launches"]] == order, "separate comparison order")
    medians = {}
    for side in ("old", "new"):
        launches = [row for row in comparison["launches"] if row["arm"] == side]
        for row in launches:
            check(row["commit"] == (head if side == "new" else comparison["previous"]), "separate version")
            check(row["content_sha256"] == first["content_sha256"], "separate output")
            check(row["tokenizer_sha256"] == first["tokenizer_sha256"], "separate tokenizer")
            check(row["sample_sha256"] == first["sample"]["file_sha256"], "separate input")
            check(row["ordered_id_digest"] == fingerprint, "separate ordered IDs")
            check(
                row["rows"] == 100000 and row["tokens"] == first["total_tokens"] and row["workers"] == 16, "workload"
            )
            check(abs(row["tokens"] / row["throughput"] - row["stage_s"]) < 0.00051, "separate throughput")
        timed = launches[1:]
        medians[side] = median(v["throughput"] for v in timed)
        print(f"Other host, {side}: stage {median(v['stage_s'] for v in timed):.3f} s")
    separate = medians["new"] / medians["old"]
    check(math.isclose(separate, comparison["relative_throughput"], rel_tol=1e-9), "independent ratio")
    expected = comparison["medians"]
    for side in ("old", "new"):
        timed = [x for x in comparison["launches"] if x["arm"] == side and x["turn"] > 0]
        for field in ("stage_s", "throughput", "elapsed_s", "peak_kib"):
            check(median(t[field] for t in timed) == expected[side][field], "separate " + field)
    for field in ("stage_s", "elapsed_s"):
        wins = 0
        for i in (1, 2, 3):
            by_arm = {v["arm"]: v[field] for v in comparison["launches"] if v["turn"] == i}
            wins += int(by_arm["new"] < by_arm["old"])
        check(wins == comparison["wins"][field], "timing wins")
    print(f"Separate comparison with our earlier code on a different x86 host: {separate:.4f}x.")


def audit_family():
    family = read("cross-model.json")
    data = read("result.json")
    own = read("environment.json")
    same = family["common_files_sha256"]
    check(family["base"] == data["base_commit"], "shared baseline")
    check(set(same) == {
        "halo/data/preprocessed/overlap_text.py", "halo/data/preprocessed/tokenization.py",
        "halo/data/sources/layout.c", "halo/data/sources/loading.py",
        "halo/data/sources/parallel_pages.py", "halo/model_loading/tokenizer_backend.py"
    }, "shared modules")
    for name, sha in same.items():
        check(re.fullmatch("[a-f0-9]{64}", sha), "source hash")
    check(len(family["rows"]) == 3, "family length")
    check({r["track"] for r in family["rows"]} == {"opt-hf", "opt-inkling", "opt-gemma"}, "other models")
    for entry in family["rows"]:
        check(re.fullmatch("[a-f0-9]{40}", entry["measured"]), "source revision")
        check(entry["command"].endswith(" measure " + entry["id"]), "secondary row")
        rates = {}
        for arm in ("base", "head"):
            measurements = entry[arm]
            check(len(measurements) == 3, "timed launches")
            for i, t in enumerate(measurements):
                check(t["worker"] > t["stage"] > 0 and t["rate"] > 0, "ordered times")
                check(abs(entry["tokens"] / t["rate"] - t["stage"]) < 0.00051, "secondary rate")
                if entry["track"] == own["track"]:
                    raw = data["points"][0][arm + "_launches"][i]
                    check(t == {"rate":raw["tokens_per_second"], "stage":raw["tokenize_s"],
                                "worker":raw["launch_seconds"]}, "same primary record")
            rates[arm] = median(t["rate"] for t in measurements)
        check(math.isclose(rates["head"] / rates["base"], entry["gain"], rel_tol=1e-9), "secondary gain")
        if entry["track"] == own["track"]:
            check(entry["result_sha256"] == digest((ROOT / "result.json").read_bytes()), "primary reference file")
            check(entry["measured"] == own["measured_commit"] and entry["model"] == own["model"]["id"], "main source")
            check(entry["command"] == own["command"], "main command")
            check(entry["block_sha256"] == own["ordered_id_digest"], "main output")
    # Compare source bytes when running inside a normal checkout. A records-only extraction omits code.
    code_root = ROOT.parents[2] if len(ROOT.parents) >= 3 else None
    if code_root and ROOT.parent.name == "results" and ROOT.parents[1].name == "competition" and (code_root / "halo").is_dir():
        for name, sha in same.items():
            f = code_root / name
            check(f.is_file() and f.resolve().is_relative_to(code_root) and digest(f.read_bytes()) == sha, name)
        print("Six shared source files match this checkout.")
    print("Three model rows checked separately. Only the primary row has full launch logs here.")


def audit_shared():
    extra = read("shared-input.json")
    primary = read("environment.json")
    raw = read("result.json")
    first = read("sample/base-1/recording.json")
    check(extra["verified"] and extra["host"] == "A800" and extra["reuse_raw_inputs"], "shared control")
    check(extra["command"] == primary["command"], "shared command")
    check(extra["head"] == raw["head_commit"] and extra["base"] == raw["base_commit"], "shared versions")
    check(extra["order"] == extra["arm_order"] == ["base", "head", "head", "base"], "sequence")
    seconds = 0
    for i, item in enumerate(extra["measures"]):
        check(item["started_empty"] is (i == 0), "new raw inputs")
        check(item["arm"] == extra["order"][i] and item["code"] == extra[item["arm"]], "arm")
        check(item["rows"] == 100000 and item["blocks"] == 391 and item["tokens"] == first["total_tokens"], "sample")
        check(item["input_sha256"] == first["sample"]["file_sha256"], "shared input bytes")
        check(item["tokenizer_sha256"] == first["tokenizer_sha256"], "shared tokenizer")
        check(item["block_sha256"] == primary["ordered_id_digest"], "shared output")
        check(item["wall_seconds"] > item["worker_seconds"] >= item["stage_seconds"] > 0, "shared clocks")
        seconds += item["wall_seconds"]
    check(len(extra["measures"]) == 4 and seconds <= extra["wall_seconds"] <= 1800, "four-command elapsed")
    print(f"Four fresh checkouts with shared original inputs finished in {extra['wall_seconds']:.1f} s on a separate host.")


def main():
    audit_files()
    audit_family()
    if (ROOT / "shared-input.json").is_file():
        audit_shared()
    head, sample, fingerprint = audit_reference()
    if (ROOT / "independent-host.json").is_file():
        audit_team_comparison(head, sample, fingerprint)
    if (ROOT / "fresh-downloads.json").is_file():
        extra = read("fresh-downloads.json")
        original = read("result.json")
        check(set(extra) == {"base", "head"}, "both download controls")
        for side in ("base", "head"):
            cold = extra[side]
            check("A800" in cold["hardware"], "separate download host")
            check(cold["inputs"] == 100000 and cold["blocks"] == 391, "fresh count")
            check(cold["total_tokens"] == sample["total_tokens"], "fresh token count")
            check(cold["reference"]["row"] == original["row"], "fresh row")
            check(cold["reference"]["workers"] == 16, "fresh workers")
            check(cold["tokenizer_revision"] == original["model"]["revision"], "fresh model")
            check(0 < cold["stage_seconds"] < cold["launch_seconds"] < cold["wall_seconds"], "fresh times")
            check(abs(cold["wall_seconds"] - cold["launch_seconds"] - cold["outside_worker_seconds"]) < 0.001, "worker timing")
            retried = side == "head" and read("environment.json")["track"] in ("opt-hf", "opt-inkling")
            check(cold["retried_before_worker"] is retried, "timeout accounting")
            check(cold["initial_timeout_seconds"] == (720 if retried else None), "initial limit")
            check(extra[side]["code"] == read("result.json")[side + "_commit"], "fresh version")
            check(extra[side]["anonymous"] and extra[side]["started_empty"], "new directories")
            check(extra[side]["reference"]["batch_digests_sha256"] == fingerprint, "fresh output")
            check(extra[side]["reference"]["tokenizer_sha256"] == sample["tokenizer_sha256"], "fresh tokenizer")
            check(extra[side]["reference"]["sample_sha256"] == sample["sample"]["file_sha256"], "fresh inputs")
        print("Additional anonymous download checks match both reference outputs.")
    if (ROOT / "fallback.json").is_file():
        check(read("fallback.json")["ordered_id_digest"] == fingerprint, "no compiler")
        fallback = read("fallback.json")
        check(fallback["head"] == head and fallback["input_rows"] == 100000, "no compiler version")
        check(abs(sample["total_tokens"] / fallback["throughput"] - fallback["stage_s"]) < 0.00051, "fallback rate")
        print("Fallback without the optional C compiler also matches.")


if __name__ == "__main__":
    main()
