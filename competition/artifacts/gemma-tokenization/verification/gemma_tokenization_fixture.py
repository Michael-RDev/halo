"""Compare two Halo checkouts on a small Gemma 4 raw-text and BFD packing fixture."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from unittest.mock import patch

if "--worker" in sys.argv:
    # A fresh process for each checkout keeps its Halo import and datasets caches isolated.
    sys.path.insert(0, str(Path.cwd()))
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset, load_from_disk
    from trl.data_utils import pack_dataset

    from halo.data.pipeline.coordinated_map import scratch_dataset_maps
    from halo.data.preprocessed import preparation
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.prepare_dataset_tool import (
        PrepareDatasetArguments,
        load_input_dataset,
        load_tokenizer,
        require_declared_columns,
    )
elif "--snapshot" not in sys.argv and not {"--help", "-h"}.intersection(sys.argv) and __name__ == "__main__":
    from huggingface_hub import snapshot_download

MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
TOKENIZER_SHA256 = "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f"
LIMIT = 16


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixture(tokenizer):
    def ids(text):
        return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]

    def boundary(prefix, target):
        for unit in (" a", " x", " 好", ". "):
            for repetitions in range(2 * target + 1):
                text = prefix + unit * repetitions
                if len(ids(text)) == target:
                    return text
        raise ValueError(f"could not construct {target} raw Gemma tokens")

    eos = tokenizer.eos_token_id
    require(eos is not None and ids(tokenizer.eos_token) == [eos], "literal EOS must be one Gemma token")
    texts = [
        None,
        "",
        "  \t\n",
        "你好 🪿 / مرحبا / e\u0301",
        boundary("under", LIMIT - 1),
        "duplicate",
        boundary("at", LIMIT),
        "",
        "literal" + tokenizer.eos_token,
        boundary("over", LIMIT + 1),
        None,
        boundary("long", 2 * LIMIT),
        "duplicate",
        "last",
    ]
    raw = {position: ids(text) for position, text in enumerate(texts) if isinstance(text, str) and text}
    require(raw[8][-1] == eos, "literal EOS must remain visible before Halo appends its own")
    require(all(eos not in raw[i] for i in (4, 6, 9, 11)), "boundary rows must distinguish clipped and appended EOS")
    return texts, raw


def positions(dataset, size):
    # The native map drops every source column. Its filter indices reference the one physical row per source doc.
    require(dataset.data.num_rows == size, "cannot trace retained source rows to a shape-preserving map")
    if dataset._indices is None:
        return list(range(size))
    return dataset._indices.column("indices").to_pylist()


def trace_calls(tokenizer, path):
    original = type(tokenizer).__call__
    path.touch(exist_ok=False)

    def counted(self, text, *args, **kwargs):
        if kwargs.get("add_special_tokens") is False and kwargs.get("truncation") is False:
            require(isinstance(text, (str, list)), f"unexpected tokenizer input {type(text)}")
            kind, count = ("scalar", 1) if isinstance(text, str) else ("list", len(text))
            # Map workers append one short record to the same local file.
            with path.open("ab", buffering=0) as stream:
                stream.write(f"{kind} {count}\n".encode())
        return original(self, text, *args, **kwargs)

    return patch.object(type(tokenizer), "__call__", counted)


def observe_tokenization(captured, size):
    tokenize = preparation.tokenize_dataset

    def observe(*arguments, **options):
        result = tokenize(*arguments, **options)
        captured["source_ordinals"] = positions(result, size)
        captured["tokenized"] = list(result)
        captured["tokenized_schema"] = result.features.to_dict()
        return result

    return patch.object(preparation, "tokenize_dataset", observe)


def worker(args):
    require(Path(preparation.__file__).resolve().is_relative_to(Path.cwd()), "Halo was imported outside the checkout")
    side = args.worker
    folder = args.output / side
    folder.mkdir(exist_ok=True)
    common = {"model_name_or_path": str(args.snapshot), "mode": "text", "max_length": LIMIT, "num_proc": args.workers}
    tokenizer = load_tokenizer(PreprocessingConfig(**common))
    texts, raw = fixture(tokenizer)
    eos = tokenizer.eos_token_id
    parquet = folder / "fixture.parquet"
    pq.write_table(pa.table({"source_ordinal": list(range(len(texts))), "text": texts}), parquet)
    source = load_input_dataset(PrepareDatasetArguments(input=str(parquet), output=str(folder)))
    require(source["train"]["text"][:] == texts, "Halo loaded a different fixture order")
    semantic = {"text": texts, "raw_lengths": {i: len(row) for i, row in raw.items()}, "eos_token_id": eos}
    calls = {}
    for packed, name in ((False, "unpacked"), (True, "bfd")):
        config = PreprocessingConfig(**common, append_eos=True, pack_sequences=packed, packing_strategy="bfd")
        require_declared_columns(source, config, str(parquet))
        gold_ids = [((ids if packed else ids[: LIMIT - 1]) + [eos]) for ids in raw.values()]
        gold_rows = [{"input_ids": ids, "attention_mask": [1] * len(ids)} for ids in gold_ids]
        actual = {}
        artifact, trace = folder / name, folder / f"{name}.calls"
        with (
            scratch_dataset_maps(str(folder / f"{name}-maps")),
            trace_calls(tokenizer, trace),
            observe_tokenization(actual, len(texts)),
        ):
            preparation.preprocess_dataset(source, tokenizer, config, str(artifact))
        require(actual["source_ordinals"] == list(raw), f"{name}: retained source indices or order changed")
        require(actual["tokenized"] == gold_rows, f"{name}: IDs, attention mask or EOS differ from the scalar oracle")
        saved = load_from_disk(str(artifact))["train"]
        actual["artifact"] = list(saved)
        actual["artifact_schema"] = saved.features.to_dict()
        if packed:
            # The official BFD row receives each complete document, including EOS. Only BFD may cut off overflow.
            gold_dataset = Dataset.from_dict({"input_ids": gold_ids})
            expected = list(pack_dataset(gold_dataset, seq_length=LIMIT, strategy="bfd"))
            require(actual["artifact"] == expected, "BFD artifact differs from scalar documents packed with TRL")
            segments = []
            for row in expected:
                start = 0
                for length in row["seq_lengths"]:
                    segments.append(tuple(row["input_ids"][start : start + length]))
                    start += length
                require(start == len(row["input_ids"]) <= LIMIT, "incorrect BFD row length")
            require(
                Counter(segments) == Counter(tuple(ids[:LIMIT]) for ids in gold_ids),
                "BFD segment loss or reorder within a document",
            )
            require(any(len(row["seq_lengths"]) > 1 for row in expected), "fixture never combined two documents")
        else:
            require(actual["artifact"] == gold_rows, "saved unpacked training rows differ from the scalar oracle")
        events = [(kind, int(size)) for kind, size in (line.split() for line in trace.read_text().splitlines())]
        require(sum(size for _, size in events) == len(raw), f"{name}: missing or repeated tokenizer inputs")
        if side == "base":
            require(
                all(kind == "scalar" for kind, _ in events), f"{name}: base did not tokenize one document per call"
            )
        else:
            require(
                all(kind == "list" and size > 0 for kind, size in events) and any(size > 1 for _, size in events),
                f"{name}: candidate did not batch documents",
            )
        calls[name] = sorted(events)
        semantic[name] = actual
    record = {
        "semantic": semantic,
        "calls": calls,
        "model": MODEL,
        "revision": REVISION,
        "workers": args.workers,
        "tokenizer_class": type(tokenizer).__qualname__,
        "tokenizer_json_sha256": hashlib.sha256((args.snapshot / "tokenizer.json").read_bytes()).hexdigest(),
    }
    (args.output / f"{side}.json").write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--snapshot", type=Path, help="local HF snapshots/<pinned revision> directory")
    parser.add_argument("--output", type=Path, required=True, help="new directory for the fixture and both artifacts")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--worker", choices=("base", "candidate"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
        return
    if args.base is None or args.candidate is None:
        parser.error("both --base and --candidate checkout paths are required")
    for tree in (args.base, args.candidate):
        require((tree / "halo/data/preprocessed/preparation.py").is_file(), f"not a Halo checkout: {tree}")
        require(not args.output.is_relative_to(tree.resolve()), f"output must be outside {tree}")
    args.output.mkdir(parents=True, exist_ok=False)
    if args.snapshot is None:
        args.snapshot = Path(
            snapshot_download(
                MODEL,
                revision=REVISION,
                token=False,
                cache_dir=args.output / "hub",
                allow_patterns=["*.json", "*.model", "*.jinja", "*.txt", "*.tiktoken"],
            )
        )
    snapshot = args.snapshot.resolve()
    require(
        snapshot.name == REVISION and (snapshot / "tokenizer.json").is_file(), f"expected Gemma snapshot {REVISION}"
    )
    require(
        hashlib.sha256((snapshot / "tokenizer.json").read_bytes()).hexdigest() == TOKENIZER_SHA256,
        "tokenizer.json differs from the pinned Gemma tokenizer",
    )
    records = []
    for side, tree in (("base", args.base), ("candidate", args.candidate)):
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "HF_DATASETS_CACHE": str(args.output / side / "datasets"),
            "HF_HUB_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
        }
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--worker",
                side,
                "--output",
                str(args.output),
                "--snapshot",
                str(snapshot),
                "--workers",
                str(args.workers),
            ],
            cwd=tree.resolve(),
            env=env,
            check=True,
        )
        records.append(json.loads((args.output / f"{side}.json").read_text()))
    require(records[0]["tokenizer_json_sha256"] == records[1]["tokenizer_json_sha256"], "different tokenizer bytes")
    require(records[0]["semantic"] == records[1]["semantic"], "cross-checkout rows, boundaries, or schemas differ")
    sys.stdout.write(
        f"PASS {MODEL}@{REVISION}: scalar/list calls, retained positions, unpacked and BFD artifacts in {args.output}\n"
    )


if __name__ == "__main__":
    main()
