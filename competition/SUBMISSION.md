# Gemma 4 raw-text tokenization

Track `opt-gemma`, category `tokenization`, on the private branch `opt-gemma`.
Team lead: @Michael-RDev

Halo passes batches of raw documents to the fast tokenizer for `google/gemma-4-26B-A4B-it`. It requests token IDs, appends the end-of-document token and builds each attention mask. For ordinary integer masks it filters rejected documents directly in Arrow. The team first implemented this path in its GLM entry.

The primary reference row is `gemma4-26b-a4b-tokenization-cpu16`. Its companion measures the complete best-fit-decreasing pack and reload over the same published FineWeb-Edu sample. The base and candidate use the same tokenizer revision, length limit and CPU affinity.

## Reproduction

From the root of either checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

[Official benchmark](https://github.com/whitecircle/halo/tree/2edfc96f20515d17341b90bbee25ac3186076df2/scripts/benchmarks/reference) · [Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)

## Acknowledgment

- Rules read and accepted by: @Michael-RDev, 2026-12-02
