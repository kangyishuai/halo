"""Recompute the reported single-point CPU comparison from its recorded evidence."""
import hashlib
import json
import math
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def verify(value, what):
    if not value:
        raise ValueError(what)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(name):
    return json.loads((root / name).read_bytes())


def block_hash(mapping):
    blocks = [[key, mapping[key]] for key in sorted(mapping, key=int)]
    return digest(json.dumps(blocks, separators=(",", ":")).encode())


def recount():
    inventory = read("sha256.json")
    for name, expected in inventory.items():
        file = (root / name).resolve(strict=True)
        verify(file.is_relative_to(root) and file.is_file(), "unexpected path")
        verify(digest(file.read_bytes()) == expected, name)
    active = {f.relative_to(root).as_posix() for f in root.rglob("*") if f.is_file() and "__pycache__" not in f.parts}
    verify(set(inventory) == active - {"sha256.json"}, "inventory")
    results = read("result.json")
    verify(results["launches"] == 8 and results["repeats"] == 3, "incomplete run")
    verify(results["points_complete"] and not results["head_changed_during_run"], "checkout")
    verify(not results["kit_modified"] and all(x["base"] == x["head"] for x in results["kit"].values()), "reference")
    verify(results["verdict"]["pass"], "kit verdict")
    point, = results["points"]
    verify(not point["within_noise"] and all(v["pass"] for v in point["checks"].values()), "point checks")
    input_row = results["row"]
    tokenization = input_row.endswith("-tokenization-cpu16")
    fields = (("tokenize_s", "tokenized_rows", "total_tokens", "tokens_per_second") if tokenization else
              ("total_s", "output_rows", "output_tokens", "input_rows_per_second"))
    unit = "tokens/s" if tokenization else "rows/s"
    sample = read("sample/base-1/recording.json")
    ordered = block_hash(sample["batch_digests"])
    cpu = sample["cpus_pinned"]
    verify(len(set(cpu)) == 16 and results["cpus_pinned"] == cpu, "CPU selection")
    verify(sample["input_rows"] == 100000, "input count")
    cold = read("empty-cache.json")
    verify(cold["base"]["reference"]["kit"] == cold["head"]["reference"]["kit"], "empty-cache reference")
    rates = {}
    print(input_row)
    for side in ("base", "head"):
        observations = []
        times = []
        metadata = cold[side]
        verify(metadata["started_empty"] and metadata["anonymous"], "cache conditions")
        identity = metadata["reference"]
        verify(identity["row"] == input_row and identity["batch_digests_sha256"] == ordered, "empty-cache digests")
        verify(identity["sample_sha256"] == sample["sample"]["file_sha256"], "sample")
        verify(identity["tokenizer_sha256"] == sample["tokenizer_sha256"], "tokenizer")
        for key in [f"warm-up-{side}"] + [f"{side}-{i}" for i in range(1, 4)]:
            prefix = "sample/" + key + "/"
            log = (root / prefix / "launch.log").read_bytes()
            verify((b"using Arrow text bake" in log) == (side == "head"), key + " Arrow route")
            verify((b"through bounded Arrow input." in log) == (side == "head"), key + " loader")
            rec = read(prefix + "recording.json")
            launch = read(prefix + "launch.json")
            verify(launch["outcome"] == "fits" and rec["workers"] == 16, key + " launch")
            verify(rec["sample"]["file_sha256"] == sample["sample"]["file_sha256"], key + " file")
            for field in ("cpus_pinned", "tokenizer_sha256", "batch_digests", "content_sha256",
                          "input_rows", "digest_columns", fields[1], fields[2]):
                verify(rec[field] == sample[field], key + " " + field)
            rate = rec[fields[3]]
            amount = rec[fields[2]] if tokenization else rec["input_rows"]
            verify(rate > 0 and math.isfinite(rate) and abs(amount / rate - rec[fields[0]]) < 0.00051, key + " rate")
            if not key.startswith("warm-up"):
                observations.append(rate)
                times.append(launch["seconds"])
        rates[side] = median(observations)
        verify(abs(rates[side] / point[side + "_rate"] - 1) < 0.0001, side + " median")
        verify(abs(median(times) - point[side + "_launch_seconds"]) < 0.051, side + " elapsed")
        print(f"{side}   {rates[side]:,.1f} {unit}, {median(times):.1f} s from launch to exit, "
              f"{metadata['wall_seconds']:.3f} s including downloads")
    ratio = rates["head"] / rates["base"]
    verify(abs(ratio - results["verdict"]["gain"]) < 0.0001, "gain")
    print(f"Speedup {ratio:.4f}x. All ordered digests agree across eight launches and two empty-cache records.")
    if "prior-comparison.json" in inventory:
        diagnostic = read("prior-comparison.json")
        verify(diagnostic["code"] == results["head_commit"], "separate comparison version")
        relative = median(diagnostic["new_stages"]) / median(diagnostic["old_stages"])
        verify(abs(relative - diagnostic["ratio"]) < 1e-5, "separate relative gain")
        print(f"Separate diagnostic versus our previous code on one machine   {relative:.4f}x")
    return ratio


if __name__ == "__main__":
    recount()
