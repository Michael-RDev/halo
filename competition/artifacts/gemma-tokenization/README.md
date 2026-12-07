# Gemma 4 raw-text preparation

Batching raised Gemma tokenization throughput by 35.76%. The target was 15%. Median time to prepare, save, and reopen the packed dataset fell from 45.974 s to 34.476 s.

The benchmarks ran on 16 CPUs of Newton's H100-equipped node in the public Halo Hopper image. They used CPU workers throughout. [Host and image record](host.txt)

Model `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. Both rows used the first 100,000 documents of FineWeb-Edu `sample-10BT`, 16 workers on pinned CPU IDs 6, 8, 10, 12, 14, 16, 18, 20, 38, 40, 42, 44, 46, 48, 50, 52, and the Hugging Face tokenizer with EOS appending, a 4,096-token packing limit and best-fit decreasing. The software caches were fresh at each launch. The kit read the sample and tokenizer files into the OS page cache before each clock. Base `2edfc96f20515d17341b90bbee25ac3186076df2`, candidate `68aa4a31353de386a5cfba75f5807f43c616b1d2`. Ordered source text SHA-256 `387c4828c71b4461d730216b73216f3bd748445a3dada02bd49e5a1d554933c5`.

The primary clock covers loading the tokenizer and data, then tokenizing and filtering before packing. The companion clock runs through saving and reopening the packed artifact. Launch-to-exit time includes imports and output verification. Each comparison interleaved its measured launches. Warmups appear in launch order and are excluded from the medians, ranges, sample coefficients of variation and organizer noise calculations.

From the first timestamp in the benchmark host log at 2026-12-03 23:39:04 UTC, the primary comparison finished in 520 s and the companion in 996 s. [Benchmark event times](attempts/rows-20261203T233905Z-sP7T0f/events.tsv)

## Tokenization

The median rate changed by +35.76% (1.3576×), outside the 2.18% noise margin. Median measured time changed by -26.34%, and median process wall time changed by -19.03%.

| Trial | Checkout | Text tokens/s | Tokenize, s | Launch to exit, s |
|---|---|---:|---:|---:|
| [warmup](official/tokenization/sample/warm-up-head/recording.json) | candidate | 3,080,571.4 | 33.606 | 51.1 |
| [warmup](official/tokenization/sample/warm-up-base/recording.json) | base | 2,303,236.0 | 44.949 | 62.3 |
| [repeat 1](official/tokenization/sample/base-1/recording.json) | base | 2,340,426.0 | 44.234 | 61.5 |
| [repeat 1](official/tokenization/sample/head-1/recording.json) | candidate | 3,113,618.2 | 33.250 | 50.3 |
| [repeat 2](official/tokenization/sample/head-2/recording.json) | candidate | 3,129,504.0 | 33.081 | 50.2 |
| [repeat 2](official/tokenization/sample/base-2/recording.json) | base | 2,305,219.3 | 44.910 | 62.0 |
| [repeat 3](official/tokenization/sample/base-3/recording.json) | base | 2,291,771.2 | 45.173 | 62.4 |
| [repeat 3](official/tokenization/sample/head-3/recording.json) | candidate | 3,131,684.3 | 33.058 | 50.1 |

| Checkout | Median text tokens/s | Min–max text tokens/s | Sample CV | Median measured, s | Median launch, s |
|---|---:|---:|---:|---:|---:|
| base | 2,305,219.3 | 2,291,771.2–2,340,426.0 | 1.09% | 44.910 | 62.0 |
| candidate | 3,129,504.0 | 3,113,618.2–3,131,684.3 | 0.32% | 33.081 | 50.2 |

The official comparison driver took 465.5 s. [Official result](official/tokenization/result.json)

## Packed dataset preparation

The median rate changed by +33.35% (1.3335×), outside the 4.16% noise margin. Median measured time changed by -25.01%, and median process wall time changed by -18.50%.

| Trial | Checkout | Input rows/s | Bake, s | Launch to exit, s |
|---|---|---:|---:|---:|
| [warmup](official/data-processing/sample/warm-up-head/recording.json) | candidate | 2,769.7 | 36.105 | 52.6 |
| [warmup](official/data-processing/sample/warm-up-base/recording.json) | base | 2,197.7 | 45.503 | 61.9 |
| [repeat 1](official/data-processing/sample/base-1/recording.json) | base | 2,195.8 | 45.542 | 61.9 |
| [repeat 1](official/data-processing/sample/head-1/recording.json) | candidate | 2,792.7 | 35.808 | 52.1 |
| [repeat 2](official/data-processing/sample/head-2/recording.json) | candidate | 2,926.2 | 34.174 | 50.7 |
| [repeat 2](official/data-processing/sample/base-2/recording.json) | base | 2,175.1 | 45.974 | 62.7 |
| [repeat 3](official/data-processing/sample/base-3/recording.json) | base | 2,150.5 | 46.500 | 63.1 |
| [repeat 3](official/data-processing/sample/head-3/recording.json) | candidate | 2,900.6 | 34.476 | 51.1 |

| Checkout | Median input rows/s | Min–max input rows/s | Sample CV | Median measured, s | Median launch, s |
|---|---:|---:|---:|---:|---:|
| base | 2,175.1 | 2,150.5–2,195.8 | 1.04% | 45.974 | 62.7 |
| candidate | 2,900.6 | 2,792.7–2,926.2 | 2.47% | 34.476 | 51.1 |

The official comparison driver took 470.4 s. [Official result](official/data-processing/result.json)

## Full-sample equality

Before packing, both checkouts retained 100,000 documents in the same source order and produced the same 103,527,061 token IDs and attention masks. Every retained document ended in EOS 1 and every mask was all ones. Ordered token-ID SHA-256 `dae5e4493a27859e2b32382bb5dc99205eb24b3ef391b0a552054c3283387cab`. Source-ordinal SHA-256 `baa5f49fbad78af4964d9ec7eaf2d6327b2d2ca1f4dcf54e2394dfff2e36d58e`.

The eight saved best-fit-decreasing artifacts matched in row order, token IDs and segment lengths across 22,159 packed rows and 90,458,604 tokens. The audit recovered all 100,000 input segments with their multiplicities, including 3,054 source documents clipped to 4,096 tokens. Ordered packed SHA-256 `b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1`. [Full parity audit](attempts/audit-20261203T235545Z-txb5vZ/full-audit/audit.json)

## Clean-checkout reproduction with staged inputs

| Checkout | Text tokens/s | Tokenize, s | Launch to exit, s |
|---|---:|---:|---:|
| [base](attempts/reproduce-20261203T235811Z-N1Ayaf/reproduce-base/measure/measure.json) | 2,334,587.0 | 44.345 | 62.6 |
| [candidate](attempts/reproduce-20261203T235811Z-N1Ayaf/reproduce-candidate/measure/measure.json) | 3,120,808.0 | 33.173 | 50.4 |

Each listed run independently matched the official per-block digest SHA-256 `9613f0d65be5d64ac055383c7ca1835c0b10276be383f923fa81969317d94186`.

## CPU correctness and tests

The 14-document fixture includes null and empty input, whitespace, multilingual text, combining characters, a duplicate, a literal EOS, and documents below, at, and beyond a 16-token limit. Both checkouts kept source positions 2, 3, 4, 5, 6, 8, 9, 11, 12, and 13 in order. With two map workers, the base called Gemma ten times and the candidate twice in each mode. The unpacked artifacts had 89 tokens. Packing started with 109 tokens and produced 89 tokens in six rows with identical boundaries. [Base fixture](fixture/base.json) · [Candidate fixture](fixture/candidate.json) · [Fixture code](verification/gemma_tokenization_fixture.py)

Ruff and all 24 focused data tests passed. The repository convention suite passed 757 tests and skipped four in its initial offline run. Nine tests also needed public Bailing model configs. Those nine had the same failures on the unmodified base and then passed on both checkouts with network access. [Focused tests](qa/targeted.log) · [Initial conventions](qa/conventions.log) · [Offline base control](qa/base-controls.log) · [Online base](qa/online/base.log) · [Online candidate](qa/online/candidate.log)

## Reproduce with public downloads

From the root of either checkout in the public Halo image on a host with at least 16 available CPUs, run

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

In the separate run below, each checkout started with an empty home, fetched its own tokenizer and data, and ran this command once. Wall time spans interpreter startup through process exit. The repeated comparison above supplies the speedup estimate.

| Checkout | Full command, s | Text tokens/s | Launch to exit, s |
|---|---:|---:|---:|
| [base](from-empty/base/wall.json) | 111.677 | [2,324,948.6](from-empty/base/measure.json) | 62.2 |
| [candidate](from-empty/candidate/wall.json) | 101.987 | [3,036,512.3](from-empty/candidate/measure.json) | 51.9 |


For a two-checkout comparison, `compare.py run` accepts the same row with `--base 2edfc96f20515d17341b90bbee25ac3186076df2 --repeats 3`. Use `gemma4-26b-a4b-data-processing-cpu16` for the packed preparation row. The first driver attempt in this workspace stopped during the Hub snapshot lookup, before any timed launch. All recorded rates above come from fresh successful comparisons. [Initial lookup log](initial-lookup.log)

The audit can be run against the saved scorecards from either platform with the command below. A full audit of the Arrow artifacts runs inside the image while the original inputs, rendered configs and per-launch datasets still exist. Omit `--json-only` and supply `--base-tree` and `--head-tree` for that mode. [Verification code](verification/verify_gemma.py)

```bash
python verification/verify_gemma.py --json-only --tokenization-out official/tokenization --packed-out official/data-processing --scratch /tmp/halo-opt-audit
```
