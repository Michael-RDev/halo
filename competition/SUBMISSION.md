# Gemma 4 raw-text tokenization

Batching Gemma tokenizer calls increased Halo's throughput by 35.76% on the published 100,000-document FineWeb-Edu sample. Median throughput rose from 2,305,219.3 to 3,129,504.0 tokens/s on the same 16 pinned CPUs of a Newton H100 node. Median process wall time fell from 62.0 to 50.2 seconds. The official tokenization row ran three measured repeats per checkout. [Every run, warmup, and output check](artifacts/gemma-tokenization/README.md)

The fast Hugging Face tokenizer now receives a batch of documents per call. Halo preserves each document's end token and builds its attention mask. It filters rejected integer-mask rows with Arrow. Source order, all 103,527,061 raw token IDs and their masks matched the base. The complete packed preparation took 34.476 seconds, down from 45.974, and yielded identical boundaries and IDs in all 22,159 packed rows.

The team first implemented this path in its GLM entry, then measured it for Google DeepMind's `opt-gemma` tokenization category. For Gemma we used `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` and the official CPU benchmark. The timings cover text preparation on one node. [Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [FineWeb-Edu data revision](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

The public fork holds the final code on branch `codex/opt-gemma-final`. [Submission branch](https://github.com/Michael-RDev/halo/tree/codex/opt-gemma-final) · [Public writeup](https://huggingface.co/spaces/MRCherryPie/halo-gemma-tokenization)

## Reproduction

From either checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

## Acknowledgment

Team lead: @Michael-RDev

- Rules read and accepted by: @Michael-RDev, 2026-12-02
