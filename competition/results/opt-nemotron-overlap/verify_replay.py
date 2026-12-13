"""Recompute both comparisons and all four independent runs. Python 3.10+, standard library."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def require(ok, name):
    if not ok:
        raise ValueError("Check failed for " + name)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def read(name):
    return json.loads((ROOT / name).read_bytes())


def inspect_files():
    inventory = read("sha256.json")
    found = set()
    for path in ROOT.rglob("*"):
        require(not path.is_symlink(), "no links")
        if path.is_file() and "__pycache__" not in path.parts:
            found.add(path.relative_to(ROOT).as_posix())
    require(found == set(inventory) | {"sha256.json"}, "inventory")
    for name, expected in inventory.items():
        source = (ROOT / name).resolve(strict=True)
        require(source.is_relative_to(ROOT), "relative file")
        require(digest(source.read_bytes()) == expected, name)


def fingerprint(blocks):
    ordered = [[key, blocks[key]] for key in sorted(blocks, key=int)]
    return digest(json.dumps(ordered, separators=(",", ":")).encode())


def margin(arms):
    # The kit drops the middle repeat's zero distance on each side.
    distances = []
    for rates in arms:
        center = median(rates)
        distances.extend(sorted(abs(v - center) / center for v in rates)[1:])
    return max(0.01, 4 * median(distances))


def record(name, first, env, commit, fast):
    data = read(name + "/recording.json")
    job = read(name + "/launch.json")
    for field in (
        "mode", "input_rows", "cpus_pinned", "workers", "tokenizer_sha256", "output_columns",
        "digest_columns", "digest_block_rows", "content_sha256", "batch_digests", "output_rows",
        "output_tokens", "max_length", "packing_strategy", "versions", "tokenizer_backend",
    ):
        require(data[field] == first[field], name + " " + field)
    require(data["halo_commit"] == commit, name + " revision")
    require(data["sample"]["file_sha256"] == first["sample"]["file_sha256"], name + " input")
    require(data["tokenizer"].split("/")[-1] == env["model"]["revision"], name + " tokenizer")
    require(job["outcome"] == "fits" and job["seconds"] > data["total_s"] > 0, name + " completion")
    require(data["gpu_name"] is None and data["world_size"] is None, name + " CPU workload")
    require(math.isclose(100000 / data["total_s"], data["input_rows_per_second"]), name + " rate")
    require(abs(data["output_tokens"] / data["output_tokens_per_second"] - data["total_s"]) < 0.00051, name)
    text = (ROOT / name / "launch.log").read_text(encoding="utf-8")
    require(("using Arrow text bake." in text) == fast, name + " batch encoding")
    require(("Loaded local text Parquet through bounded Arrow input." in text) == fast, name + " input path")
    require(text.count("INFO [packing the train split] Main (rank 0)...") == 1, name + " packing")
    return data, job


def compare(folder, env, first):
    primary = folder == ""
    label = "Official baseline" if primary else "Earlier team revision"
    result = read(folder + "result.json")
    expected_base = env["base"] if primary else env["previous"]
    require(result["base_commit"] == expected_base, "base revision")
    require(result["head_commit"] == env["measured"] == result["head"]["commit"], "measured revision")
    require(not result["head"]["modified"] and not result["head_changed_during_run"], "clean revision")
    require(result["head"]["changes_sha256"] == digest(b""), "clean working tree")
    require(not result["kit_modified"] and all(v["head"] == v["base"] for v in result["kit"].values()), "kit")
    require(result["kit"] == read("result.json")["kit"], "same kit for both comparisons")
    require(result["repeats"] == 3 and result["launches"] == 8 and result["warm_up"] == "run", "launch count")
    require(result["verdict"]["pass"] and not result["verdict"]["failed"], "verdict")
    require(result["points_complete"] and not result["points_missing"], "complete row")
    require(result["row"] == env["reference_row"] and result["model"] == env["model"], "row and model")
    require(result["method"] == "data-processing" and result["unit"] == "rows", "metric")
    require(result["data_sha256"]["text_sha256"] == env["data"]["text_sha256"], "text sample")
    require(result["data_sha256"]["file_sha256"] == first["sample"]["file_sha256"], "sample file")
    require(result["cpus_pinned"] == first["cpus_pinned"] and result["versions"] == first["versions"], "setup")
    point, = result["points"]
    require(point["base_fits"] and point["head_fits"] and not point["fit_problems"], "point fit")
    checks = point["checks"]
    require(set(checks) == {"inputs", "batch_digests", "cold_launches", "whole_launch"}, "check list")
    require(all(x["pass"] for x in checks.values()), "all checks pass")
    runs, stats, identities = [], {}, set()
    for side in ("base", "head"):
        rates, stage, times = [], [], []
        for i in range(4):
            key = f"{side}-{i}" if i else f"warm-up-{side}"
            name = folder + "sample/" + key
            revision = env["measured"] if side == "head" else None  # compare.py exports the base tree
            data, launcher = record(name, first, env, revision, side == "head" or not primary)
            identities.add(launcher["identity"])
            if not i:
                warm, initial = data["total_s"], launcher["seconds"]
                continue
            rates.append(data["input_rows_per_second"])
            stage.append(data["total_s"])
            times.append(launcher["seconds"])
            row = point[side + "_launches"][i - 1]
            require(row["total_s"] == stage[-1] and row["launch_seconds"] == times[-1], name + " times")
            require(row["input_rows_per_second"] == rates[-1], name + " launch throughput")
        runs.append(rates)
        stats[side] = (median(rates), median(stage), median(times))
        require(rates == point[side + "_repeats"] and median(rates) == point[side + "_rate"], "timed repeats")
        require(median(times) == point[side + "_launch_seconds"], "worker time")
        require(checks["cold_launches"][side] == {
            "warm_up_s": warm, "measured_median_s": median(stage),
            "ratio": round(warm / median(stage), 3), "warm_up_launch_s": initial,
        }, "warm-up")
    require(len(identities) == 8, "distinct launches")
    require(checks["cold_launches"]["limit"] == 4 and checks["cold_launches"]["head"]["ratio"] <= 4, "warm-up limit")
    a, b = stats["base"], stats["head"]
    raw = b[0] / a[0]
    noise = margin(runs)
    inside = abs(raw - 1) < noise
    gain = 1 if inside else raw
    require(inside == point["within_noise"] and math.isclose(noise, point["noise_margin"]), "noise")
    require(math.isclose(gain, point["speedup"]) and math.isclose(gain, result["verdict"]["gain"]), "gain")
    saved, wall = a[1] - b[1], a[2] - b[2]
    needed = 0.75 * saved - 10.0
    whole = checks["whole_launch"]
    for field, val in (("clock_saved_s", saved), ("launch_saved_s", wall), ("needed_s", needed),
                       ("margin_s", wall - needed)):
        require(whole[field] == round(val, 2), field)
    require(saved <= 0 or wall >= needed, "whole process")
    report = (ROOT / folder / "report.txt").read_text(encoding="utf-8")
    require(report.startswith(f"{result['row']}: base {expected_base[:12]}, head {env['measured'][:12]}"), "receipt")
    line, = [s.split() for s in report.splitlines() if s.startswith("whole sample")]
    require(line[2:5] == [f"{a[0]:,.1f}", f"{b[0]:,.1f}", f"{gain:.3f}"], "report rates")
    for field, val in (("baseline", a[0]), ("value", b[0])):
        numbers = re.findall(rf"(?m)^ +{field}: ([0-9.]+)$", report)
        require(len(numbers) == 2 and all(abs(float(n) - val) <= 0.051 for n in numbers), "report " + field)
    print(f"{label} vs candidate | {a[0]:,.1f} to {b[0]:,.1f} rows/s | {gain:.4f}x | margin {noise:.2%}")
    print(f"  Stage {a[1]:.3f} to {b[1]:.3f} s | worker {a[2]:.1f} to {b[2]:.1f} s")
    return stats, gain


def independent(env, first):
    fresh = read("fresh.json")
    require(fresh["command"] == env["command"], "fresh command")
    require(fresh["base"] == env["base"] and fresh["head"] == env["measured"], "fresh revisions")
    entries = fresh["runs"]
    require([r["side"] for r in entries] == ["base", "head", "head", "base"], "execution order")
    require(len(entries) == 4 and fresh["independent_directories"] == 4, "four checkouts")
    roots = set()
    elapsed = []
    for i, run in enumerate(entries):
        side = run["side"]
        name = f"downloads/{i}-{side}"
        code = env["base"] if side == "base" else env["measured"]
        data, launch = record(name, first, env, code, side == "head")
        command = read(name + "/measure.json")
        require(command["row"] == env["reference_row"], "fresh row")
        require(command["workers"] == 16 and command["cpus_pinned"] == data["cpus_pinned"], "fresh CPUs")
        require(command["rate"] == data["input_rows_per_second"], "fresh rate")
        require(command["seconds"] == launch["seconds"] == run["worker_s"], "fresh worker")
        require(data["total_s"] == run["stage_s"] and run["seconds"] > run["worker_s"], "fresh times")
        require(command["sample_sha256"] == data["sample"]["file_sha256"], "fresh sample")
        require(command["tokenizer_sha256"] == data["tokenizer_sha256"], "fresh tokenizer")
        require(command["batch_digests_sha256"] == env["ordered_digest"], "fresh output")
        kit = read("result.json")["kit"]
        require(command["kit"] == {k: v["base"] for k, v in kit.items()}, "fresh kit")
        source = Path(data["sample"]["path"])
        root, = [d for d in source.parents if d.name.startswith("halo-empty-")]
        require(source.is_relative_to(root / "halo"), "sample directory")
        require(Path(data["tokenizer"]).is_relative_to(root / "hf"), "tokenizer directory")
        roots.add(root.name)
        elapsed.append(run["seconds"])
    require(len(roots) == 4, "distinct download locations")
    require(sum(elapsed) <= fresh["elapsed_s"] <= fresh["with_container_s"] <= 1800, "four commands")
    print("Four commands including downloads, seconds | " + ", ".join(f"{n:.2f}" for n in elapsed))
    print(f"Elapsed with local setup {fresh['elapsed_s']:.2f} s | with container {fresh['with_container_s']:.2f} s")


def audit():
    inspect_files()
    env = read("environment.json")
    first = read("sample/base-1/recording.json")
    require(env["hardware"] == "NVIDIA H100 PCIe" and env["measurement"] == "CPU", "host")
    require(first["workers"] == 16 and first["cpus_pinned"] == list(range(16)), "pinned CPUs")
    require(first["input_rows"] == env["data"]["rows"] == 100000, "input rows")
    require(first["digest_block_rows"] == 256 and len(first["batch_digests"]) == 1, "block size")
    blocks = len(first["batch_digests"]["0"])
    require(blocks == math.ceil(first["output_rows"] / 256) and first["output_tokens"] > 0, "output counts")
    require(fingerprint(first["batch_digests"]) == env["ordered_digest"], "ordered blocks")
    require(env["reference_row"].endswith("-data-processing-cpu16"), "data processing row")
    flags = ("HALO_ARROW_TEXT_BAKE", "HALO_DIRECT_TEXT_PARQUET", "HALO_OVERLAP_TEXT", "HALO_PARALLEL_PAGES")
    require(env["command"].split() == [name + "=1" for name in flags] +
            ["python", "scripts/benchmarks/reference/compare.py", "measure", env["reference_row"]], "command")
    require(len({env["measured"], env["previous"], env["base"]}) == 3, "version identities")
    require(all(env["versions"][k] == v for k, v in first["versions"].items()), "software versions")
    compare("", env, first)
    compare("earlier/", env, first)
    independent(env, first)
    print(f"All outputs agree across {blocks} ordered blocks, {first['output_rows']:,} rows and "
          f"{first['output_tokens']:,} tokens.")


if __name__ == "__main__":
    audit()
