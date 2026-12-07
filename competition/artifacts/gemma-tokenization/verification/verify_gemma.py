"""Audit both Gemma CPU rows. Only the full Arrow comparison requires the Halo image."""

import argparse
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

MODEL = {"id": "google/gemma-4-26B-A4B-it", "revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"}
TEXT_SHA = "387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5"
SHAPES = {
    "tokenization": ("tokens_per_second", "tokenize_s", "tokenized_rows", "total_tokens", ["input_ids"]),
    "data-processing": (
        "input_rows_per_second",
        "total_s",
        "output_rows",
        "output_tokens",
        ["input_ids", "seq_lengths"],
    ),
}
SIDES = ("base", "head")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def close(a, b, what, tolerance=1e-8):
    check(math.isclose(a, b, rel_tol=tolerance, abs_tol=1e-10), f"{what} differs: {a} versus {b}")


def run_records(out, mode):
    result = read(out / "result.json")
    (point,) = result["points"]
    rate, clock, row_key, tok_key, columns = SHAPES[mode]
    check(
        result["row"] == f"gemma4-26b-a4b-{mode}-cpu16" and result["model"] == MODEL,
        f"{out}: wrong row or model revision",
    )
    check(result["data_sha256"]["text_sha256"] == TEXT_SHA, f"{out}: wrong FineWeb-Edu text digest")
    check(
        result["verdict"]["pass"]
        and result["points_complete"]
        and not result["kit_modified"]
        and not result["head_changed_during_run"]
        and not result["points_missing"]
        and not result["points_outside_row"],
        f"{out}: failed integrity or coverage gate",
    )
    check(
        not result["head"]["modified"]
        and len(result["row_points"]) == 1
        and result["row_points"][0]["key"] == result["row_points"][0]["measured"] == point["key"] == "sample",
        f"{out}: expected one clean whole-sample point",
    )
    check(
        set(point["checks"]) >= {"inputs", "batch_digests", "cold_launches", "whole_launch"}
        and all(x["pass"] for x in point["checks"].values()),
        f"{out}: failed official CPU checks",
    )
    cpus = result["cpus_pinned"]
    check(len(cpus) == len(set(cpus)) == 16 and result["repeats"] >= 3, f"{out}: CPU or repeat count differs")
    plan = [(f"warm-up-{s}", s, True) for s in SIDES[::-1]]
    for i in range(result["repeats"]):
        plan.extend((f"{s}-{i + 1}", s, False) for s in (SIDES if i % 2 == 0 else SIDES[::-1]))
    launches, rates, wall, reference, dirs = [], {s: [] for s in SIDES}, {s: [] for s in SIDES}, None, {}
    for name, side, warm in plan:
        directory = out / "sample" / name
        rec = read(directory / "recording.json")
        launch = read(directory / "launch.json")
        dirs[name] = directory
        check(launch["outcome"] == "fits" and rec["mode"] == mode, f"{directory}: incomplete or different row")
        check(
            rec["input_rows"] == 100_000
            and rec["workers"] == 16
            and rec["cpus_pinned"] == cpus
            and rec["digest_columns"] == columns
            and rec["max_length"] == 4096
            and rec["tokenizer_backend"] == "hf"
            and rec["packing_strategy"] == "bfd",
            f"{directory}: invalid control",
        )
        check(
            Path(rec["tokenizer"]).name == MODEL["revision"] and rec["tokenizer_sha256"],
            f"{directory}: tokenizer identity",
        )
        check(
            rec["halo_commit"] in ((None, result["base_commit"]) if side == "base" else (result["head_commit"],)),
            f"{directory}: checkout differs from result",
        )
        check(
            rec["env"]["HALO_DATASET_NUM_PROC"] == "16" and rec["versions"] == result["versions"],
            f"{directory}: environment differs",
        )
        check(rec[clock] > 0 and 0 < rec[clock] <= launch["seconds"] + 0.06, f"{directory}: invalid clock")
        measured_tokens = rec[tok_key] if mode == "tokenization" else rec["input_rows"]
        # The kit rounds its elapsed clock to milliseconds. The tokenizer rate uses the unrounded value.
        check(abs(measured_tokens / rec[rate] - rec[clock]) <= 0.00051, f"{directory}: rate/count/clock mismatch")
        check(
            rec["cpu_seconds"] <= 1.05 * 16 * rec[clock] + 1.0
            and (rec.get("cgroup_cpu_seconds") is None or rec["cgroup_cpu_seconds"] <= 1.05 * 16 * rec[clock] + 1.0),
            f"{directory}: exceeded official CPU budget",
        )
        identical = (
            rec["content_sha256"],
            rec["batch_digests"],
            rec[row_key],
            rec[tok_key],
            rec["sample"]["file_sha256"],
            rec["tokenizer_sha256"],
            rec["env"],
            rec["digest_block_rows"],
        )
        check(
            len(rec["batch_digests"]["0"]) == math.ceil(rec[row_key] / rec["digest_block_rows"]),
            f"{directory}: missing block",
        )
        if reference is None:
            reference = identical
        check(identical == reference, f"{directory}: digest, training data, or controls differ")
        if not warm:
            rates[side].append(rec[rate])
            wall[side].append(launch["seconds"])
        launches.append(
            {
                "launch": name,
                "rate": rec[rate],
                "measured_seconds": rec[clock],
                "launch_seconds": launch["seconds"],
                "cgroup_cpu_seconds": rec.get("cgroup_cpu_seconds"),
                "cpu_seconds": rec["cpu_seconds"],
                "stages": rec.get("stage_seconds", {"load": rec.get("load_s")}),
            }
        )
    measured = {}
    deviations = []
    for side in SIDES:
        speeds = rates[side]
        center = statistics.median(speeds)
        check(speeds == point[f"{side}_repeats"], f"{out}: recorded {side} repeat rates differ")
        close(center, point[f"{side}_rate"], "median rate")
        close(statistics.median(wall[side]), point[f"{side}_launch_seconds"], "median launch")
        ds = sorted(abs(v - center) / center for v in speeds)
        deviations += ds[len(ds) % 2 :]
        measured[side] = {
            "median": center,
            "cv_percent": 100 * statistics.stdev(speeds) / statistics.mean(speeds),
            "median_clock_s": statistics.median(
                x["measured_seconds"] for x in launches if x["launch"].startswith(side + "-")
            ),
            "median_launch_s": statistics.median(wall[side]),
        }
    noise = max(0.01, 4 * statistics.median(deviations))
    ratio = measured["head"]["median"] / measured["base"]["median"]
    close(noise, point["noise_margin"], "noise margin")
    close(1.0 if abs(ratio - 1) < noise else ratio, point["speedup"], "official speedup")
    close(point["speedup"], result["verdict"]["gain"], "whole-sample scored gain")
    report = {
        "launches": launches,
        "rates": measured,
        "raw_ratio": ratio,
        "official_ratio": point["speedup"],
        "noise": noise,
        "inside_noise": point["within_noise"],
        "timing_target": ratio >= 1.15 and point["speedup"] >= 1.15,
        "batch_blocks": len(reference[1]["0"]),
        "rows": reference[2],
        "tokens": reference[3],
        "ordered_sha256": reference[0],
        "sample_sha256": reference[4],
        "tokenizer_sha256": reference[5],
        "cpus": cpus,
        "env": reference[6],
        "official_elapsed_s": result["wall_seconds"],
        "checks": list(point["checks"]),
    }
    check(report["sample_sha256"] == result["data_sha256"]["file_sha256"], f"{out}: sample differs from result")
    return result, report, dirs


def raw_worker(out, directory):
    """Run an untimed tokenization in the selected checkout. The record-only audit runs without Halo or Arrow."""
    import numpy as np  # noqa: PLC0415
    import pyarrow.parquet as pq  # noqa: PLC0415

    from halo.data.pipeline.coordinated_map import scratch_dataset_maps  # noqa: PLC0415
    from halo.data.preprocessed.tokenization import tokenize_dataset  # noqa: PLC0415
    from scripts.benchmarks.reference import preparation as prep  # noqa: PLC0415

    cfg = directory / "config.yaml"
    record = read(directory / "recording.json")
    check(prep.apply_cpu_pin(16) == record["cpus_pinned"], "audit affinity differs from official affinity")
    args, config = prep.parse_preparation_config(str(cfg), [], 16)
    check(
        file_hash(args.input) == record["sample"]["file_sha256"] and file_hash(cfg) == record["config_sha256"],
        "rendered config or input changed",
    )
    parquet = pq.ParquetFile(args.input)
    texts = (text for part in parquet.iter_batches(columns=["text"]) for text in part.column(0).to_pylist())
    check(prep.text_sha256(texts) == TEXT_SHA, "input order differs from public FineWeb-Edu sample")
    tk = prep.load_tokenizer(config)
    check(
        prep.tokenizer_sha256(tk) == record["tokenizer_sha256"] and tk.eos_token_id is not None,
        "tokenizer fingerprint or EOS differs",
    )
    dataset = prep.load_input_dataset(args)
    prep.require_declared_columns(dataset, config, args.input)
    source = dataset["train"]
    with scratch_dataset_maps(str(out / "maps")):
        rows = tokenize_dataset(source, tk, config, "train")
        indices = rows._indices
        check(
            rows.data.num_rows == len(source),
            "tokenization map cardinality prevents physical source ordinal inference",
        )
        ordinals = (
            np.arange(len(source), dtype="<u8")
            if indices is None
            else indices.column("indices").to_numpy().astype("<u8")
        )
        expected, offset = [], 0
        for part in parquet.iter_batches(columns=["text"]):
            texts = part.column(0).to_pylist()
            expected.extend(offset + i for i, text in enumerate(texts) if isinstance(text, str) and text)
            offset += len(texts)
        check(np.array_equal(ordinals, expected), "retained source ordinals or their order differ")
        check(set(rows.column_names) == {"input_ids", "attention_mask"}, f"raw columns differ: {rows.column_names}")
        digest = prep.digest_rows(rows, ["input_ids"])
        check(
            digest["content_sha256"] == record["content_sha256"]
            and digest["batch_digests"] == record["batch_digests"]
            and digest["tokens"] == record["total_tokens"]
            and digest["rows"] == record["tokenized_rows"],
            "untimed raw rows differ from the official timing launch",
        )
        rows.save_to_disk(str(out / "raw"))
        np.save(out / "ordinals.npy", ordinals, allow_pickle=False)
    (out / "identity.json").write_text(json.dumps({"eos": tk.eos_token_id, "tokenizer_class": type(tk).__name__}))


def chunks(dataset, columns):
    return dataset.select_columns(columns).with_format("arrow").iter(batch_size=256)


def full_equal(left, right, columns, what):
    check(
        len(left) == len(right) and set(left.column_names) == set(right.column_names) == set(columns),
        f"{what}: schema/count mismatch",
    )
    for i, (a, b) in enumerate(zip(chunks(left, columns), chunks(right, columns), strict=True)):
        check(a.equals(b), f"{what}: differs from row {i * 256}")


def ints(table, name):
    """Normalise a sliced list column's offsets and return values exactly within its slice."""
    array = table.column(name).combine_chunks()
    flat = array.flatten()
    check(not array.null_count and not flat.null_count, f"null in {name}")
    offsets = array.offsets.to_numpy()
    return offsets - offsets[0], flat.to_numpy()


def signature(values):
    return hashlib.sha256(values.astype("<i4", copy=False).tobytes()).digest()


def raw_structure(ds, eos):
    import numpy as np  # noqa: PLC0415

    clipped = tokens = 0
    segments = Counter()
    for table in chunks(ds, ["input_ids", "attention_mask"]):
        offsets, ids = ints(table, "input_ids")
        masks, flags = ints(table, "attention_mask")
        lengths = np.diff(offsets)
        check(
            np.all(lengths > 0) and np.array_equal(offsets, masks) and np.all(flags == 1),
            "invalid pre-pack mask or row length",
        )
        check(np.all(ids[offsets[1:] - 1] == eos), "pre-pack EOS differs")
        clipped += int(np.sum(lengths > 4096))
        for lo, hi in zip(offsets[:-1], offsets[1:], strict=True):
            segment = ids[lo : min(hi, lo + 4096)]
            segments[signature(segment)] += 1
            tokens += len(segment)
    return segments, clipped, tokens


def packed_structure(ds, expected):
    import numpy as np  # noqa: PLC0415

    segments = Counter()
    for table in chunks(ds, ["input_ids", "seq_lengths"]):
        offsets, ids = ints(table, "input_ids")
        lengths_offsets, lengths = ints(table, "seq_lengths")
        check(
            np.all(np.diff(offsets) > 0)
            and np.all(np.diff(offsets) <= 4096)
            and np.all(np.diff(lengths_offsets) > 0)
            and np.all(lengths > 0),
            "invalid packed shape",
        )
        summed = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
        check(np.array_equal(summed[lengths_offsets], offsets), "seq_lengths do not partition packed input IDs")
        for lo, hi in zip(summed[:-1], summed[1:], strict=True):
            segments[signature(ids[lo:hi])] += 1
    check(segments == expected, "BFD changed a source document prefix, multiplicity or segment boundary")


def run_full(args, results, dirs):
    import numpy as np  # noqa: PLC0415
    from datasets import load_from_disk  # noqa: PLC0415

    raw_dirs, packed_dirs = dirs
    with tempfile.TemporaryDirectory(dir=args.scratch, prefix="raw-rows-") as temp:
        temporary = Path(temp)
        for side, tree in zip(SIDES, (args.base_tree, args.head_tree), strict=True):
            tree = tree.resolve()
            if (tree / ".git").exists():
                commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
                check(commit == results[f"{side}_commit"], f"{side} checkout commit differs")
                subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "halo", "scripts"], cwd=tree, check=True)
            else:
                check(
                    side == "base" and tree.name == results["base_commit"],
                    "base export must be official trees/<base_commit>",
                )
            dest = temporary / side
            dest.mkdir()
            env = os.environ | {
                "PYTHONPATH": str(tree),
                "HF_DATASETS_CACHE": str(dest / "datasets-cache"),
                "HF_HUB_OFFLINE": "1",
                "HF_DATASETS_OFFLINE": "1",
                "HALO_DATASET_NUM_PROC": "16",
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": "",
            }
            for key, value in results["official"]["tokenization"]["env"].items():
                if value is None:
                    env.pop(key, None)
                else:
                    env[key] = value
            with (args.scratch / f"{side}-raw.log").open("w") as log:
                subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        str(Path(__file__).resolve()),
                        "_raw",
                        str(dest),
                        str(raw_dirs[side + "-1"]),
                    ],
                    cwd=tree,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
        sides = [temporary / s for s in SIDES]
        base, head = [load_from_disk(str(s / "raw")) for s in sides]
        ords, head_ords = [np.load(s / "ordinals.npy", allow_pickle=False) for s in sides]
        check(np.array_equal(ords, head_ords), "pre-pack source ordinals differ")
        base_id, head_id = [read(s / "identity.json") for s in sides]
        check(base_id == head_id, "tokenizer class or EOS differs")
        full_equal(base, head, ["input_ids", "attention_mask"], "pre-pack rows")
        segments, clipped, kept_tokens = raw_structure(base, base_id["eos"])
        canonical = load_from_disk(str(packed_dirs["base-1"] / "output/prepared"))["train"]
        packed_structure(canonical, segments)
        expected = results["official"]["data-processing"]
        check(
            len(canonical) == expected["rows"] and kept_tokens == expected["tokens"],
            "packed saved rows or token count differs from official row",
        )
        # Recompute original recording digests for the golden artifact before checking every other artifact against it.
        sys.path.insert(0, str(args.base_tree.resolve()))
        from scripts.benchmarks.reference.preparation import digest_rows  # noqa: PLC0415

        actual = digest_rows(canonical, ["input_ids", "seq_lengths"])
        ref = read(packed_dirs["base-1"] / "recording.json")
        check(
            actual["content_sha256"] == expected["ordered_sha256"] and actual["batch_digests"] == ref["batch_digests"],
            "saved packed artifact differs from recording",
        )
        for name, directory in packed_dirs.items():
            if name != "base-1":
                baked = load_from_disk(str(directory / "output/prepared"))["train"]
                full_equal(canonical, baked, ["input_ids", "seq_lengths"], name)
        ord_sha = hashlib.sha256(ords.astype("<u8", copy=False).tobytes()).hexdigest()
        return {
            "prepack_rows": len(base),
            "prepack_columns": ["input_ids", "attention_mask"],
            "source_ordinal_sha256": ord_sha,
            "eos_id": base_id["eos"],
            "tokenizer_class": base_id["tokenizer_class"],
            "all_raw_eos_and_masks_valid": True,
            "packed_artifacts_checked": len(packed_dirs),
            "packed_columns": ["input_ids", "seq_lengths"],
            "packed_tokens": kept_tokens,
            "bfd_segments": sum(segments.values()),
            "source_documents_clipped_by_bfd": clipped,
            "exact_raw_rows_and_masks": True,
            "exact_packed_rows": True,
            "bfd_segment_prefix_multiset_equal": True,
        }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokenization-out", type=Path, required=True)
    p.add_argument("--packed-out", type=Path, required=True)
    p.add_argument("--base-tree", type=Path)
    p.add_argument("--head-tree", type=Path)
    p.add_argument("--scratch", type=Path, required=True)
    p.add_argument(
        "--json-only", action="store_true", help="Audit official records only, for downloaded JSONs on any host."
    )
    args = p.parse_args()
    outs = [args.tokenization_out.resolve(), args.packed_out.resolve()]
    args.scratch = args.scratch.resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    official = [run_records(out, mode) for out, mode in zip(outs, SHAPES, strict=True)]
    token, packed = [o[0] for o in official]
    for key in ("base_commit", "head_commit", "cpus_pinned", "model", "versions"):
        check(token[key] == packed[key], f"official rows differ on {key}")
    check(token["data_sha256"] == packed["data_sha256"], "official rows measured different source samples")
    reports = [o[1] for o in official]
    for key in ("sample_sha256", "tokenizer_sha256", "env"):
        check(reports[0][key] == reports[1][key], f"official rows differ on {key}")
    result = {k: token[k] for k in ("base_commit", "head_commit", "cpus_pinned", "model", "versions", "data_sha256")}
    result["official"] = dict(zip(SHAPES, reports, strict=True))
    result["primary_15_percent_outside_noise"] = reports[0]["timing_target"] and not reports[0]["inside_noise"]
    packed_rates = reports[1]["rates"]
    result["companion_median_bake_faster"] = (
        packed_rates["head"]["median_clock_s"] < packed_rates["base"]["median_clock_s"]
    )
    result["companion_median_launch_faster"] = (
        packed_rates["head"]["median_launch_s"] < packed_rates["base"]["median_launch_s"]
    )
    if not args.json_only:
        check(args.base_tree and args.head_tree, "full validation requires --base-tree and --head-tree")
        result["full_artifact_parity"] = run_full(args, result, [o[2] for o in official])
    target = args.scratch / ("official-records.json" if args.json_only else "audit.json")
    target.write_text(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(f"{target}\n")


if __name__ == "__main__":
    try:
        if sys.argv[1:2] == ["_raw"]:
            raw_worker(Path(sys.argv[2]), Path(sys.argv[3]))
        else:
            main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as error:
        sys.exit(f"Gemma audit failed: {error}")
