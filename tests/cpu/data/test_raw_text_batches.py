"""Batched raw-text preparation preserves each document's IDs, mask and EOS in source order."""

import pytest
from datasets import Dataset

from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from tests.common.tiny_models import word_level_tokenizer

_WORDS = ("a", "b", "c", "d", "e", "f", "中文", "مرحبا", "café", "🙂")
_DOCUMENTS = ("", None, "  \t", "中文 مرحبا", "café 🙂", "", "a b c", "b c d e", "c d e f a", "f <eos>")
_MAX_LENGTH = 4


@pytest.mark.parametrize(
    ("workers", "packed", "append_eos", "has_eos"),
    [
        (1, False, True, True),
        (2, False, True, True),
        (2, True, True, True),
        (1, False, False, True),
        (1, False, True, False),
    ],
)
def test_raw_text_keeps_scalar_rows_in_source_order(tmp_path, monkeypatch, workers, packed, append_eos, has_eos):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(_WORDS)
    tokenizer.truncation_side = "left"  # Halo keeps the document prefix even on left-truncating tokenizers.
    if not has_eos:
        tokenizer.eos_token = None
    config = PreprocessingConfig(
        model_name_or_path="local",
        mode="text",
        text_field="body",
        max_length=_MAX_LENGTH,
        pack_sequences=packed,
        append_eos=append_eos,
        num_proc=workers,
    )
    dataset = Dataset.from_dict({"body": _DOCUMENTS, "source_row": list(range(len(_DOCUMENTS)))})
    result = tokenize_dataset(dataset, tokenizer, config)

    ending = [tokenizer.eos_token_id] if append_eos and has_eos else []
    # The whitespace tokenizer emits no content for source row 2. Its EOS alone can retain that row.
    kept = ([2] if ending else []) + [3, 4, 6, 7, 8, 9]
    assert set(result.column_names) == {"input_ids", "attention_mask"}
    assert len(result) == len(kept)
    for source_row, actual in zip(kept, result, strict=True):
        scalar = tokenizer(_DOCUMENTS[source_row], add_special_tokens=False, truncation=False)["input_ids"]
        ids = (scalar if packed else scalar[: _MAX_LENGTH - len(ending)]) + ending
        assert actual == {"input_ids": ids, "attention_mask": [1] * len(ids)}, f"source row {source_row}"


def test_raw_text_batches_only_nonempty_documents(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", max_length=_MAX_LENGTH, num_proc=1)
    calls = []
    encode = type(tokenizer).__call__

    def record_call(self, text, *args, **kwargs):
        calls.append(text)
        return encode(self, text, *args, **kwargs)

    monkeypatch.setattr(type(tokenizer), "__call__", record_call)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(Dataset.from_dict({"text": ["", None]}), tokenizer, config)
    assert calls == []
    tokenize_dataset(Dataset.from_dict({"text": [None, "中文", "", "مرحبا"]}), tokenizer, config)
    assert calls == [["中文", "مرحبا"]]
    # All-rejected batches before a one-document tail must still infer integer list columns.
    tail = tokenize_dataset(Dataset.from_dict({"text": [""] * 256 + ["café"]}), tokenizer, config)
    assert calls == [["中文", "مرحبا"], ["café"]]
    ids = [tokenizer.convert_tokens_to_ids("café"), tokenizer.eos_token_id]
    assert list(tail) == [{"input_ids": ids, "attention_mask": [1, 1]}]


def test_zero_token_documents_before_a_real_row(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", append_eos=False, num_proc=1)
    # A whole map batch encodes to empty lists. Arrow must still accept IDs from the next batch.
    dataset = Dataset.from_dict({"text": [" \t"] * 256 + ["café"]})
    assert tokenizer(" \t", add_special_tokens=False)["input_ids"] == []
    result = tokenize_dataset(dataset, tokenizer, config)
    assert list(result) == [{"input_ids": [tokenizer.convert_tokens_to_ids("café")], "attention_mask": [1]}]


def test_filtered_raw_text_uses_the_dataset_transform(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", num_proc=1)

    def mask_all(batch):
        if "attention_mask" in batch:
            batch["attention_mask"] = [[0] * len(mask) for mask in batch["attention_mask"]]
        return batch

    source = Dataset.from_dict({"text": ["a", "", "b"]}).with_transform(mask_all)
    with pytest.raises(ValueError, match="Every example in the 'train' split was dropped"):
        tokenize_dataset(source, tokenizer, config)


def test_raw_text_preserves_existing_boolean_mask_column(tmp_path, monkeypatch):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", num_proc=1)
    source = Dataset.from_dict({"text": ["", "b"], "attention_mask": [[True], [False]]})
    result = tokenize_dataset(source, tokenizer, config)
    assert result["input_ids"][:] == [[tokenizer.convert_tokens_to_ids("b"), tokenizer.eos_token_id]]
    assert result["attention_mask"][:] == [[True, True]]
    assert result.features["attention_mask"] == source.features["attention_mask"]


@pytest.mark.parametrize("fmt", [None, "numpy"])
def test_filtered_raw_text_preserves_selected_order_and_format(tmp_path, monkeypatch, fmt):
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path))
    tokenizer = word_level_tokenizer(_WORDS)
    config = PreprocessingConfig(model_name_or_path="local", mode="text", num_proc=2)
    source = Dataset.from_dict({"text": ["", "a", "b", "c"]}).select([3, 0, 2, 3, 1]).with_format(fmt)
    result = tokenize_dataset(source, tokenizer, config)
    assert result.format["type"] == fmt
    assert result.column_names == ["input_ids", "attention_mask"]
    for row, text in zip(result, ["c", "b", "c", "a"], strict=True):
        assert list(row["input_ids"]) == [tokenizer.convert_tokens_to_ids(text), tokenizer.eos_token_id]
        assert list(row["attention_mask"]) == [1, 1]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
