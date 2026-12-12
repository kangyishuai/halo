#!/usr/bin/env python
"""The text bake's batch map drops its rejected rows itself: the one tokenizing pass emits only valid rows, so no
filter pass reads the token lists back, while the count, the all-rejected refusal and the per-row rules survive."""

import logging

import pyarrow as pa
import pytest
from datasets import Dataset

from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

# Empty, whitespace, null, a special-token string, one document over the cap and two inside it.
_TEXTS = [
    "",
    "   \n\t",
    None,
    "alpha beta",
    "alpha <|special|> beta",
    " ".join(["word"] * 40),
    " ".join(["word"] * 15),
]


class _WordTokenizer:
    """Whitespace tokenizer with the surface the batch map reads; the batch call returns each document's ids."""

    name_or_path = "fake/text-bake-tokenizer"
    vocab_size = 32000
    bos_token = None
    bos_token_id = None
    eos_token_id = 7
    chat_template = "{{ messages }}"
    split_special_tokens = False

    def __len__(self):
        return self.vocab_size

    def __call__(
        self,
        text,
        add_special_tokens=True,
        truncation=False,
        padding=False,
        max_length=None,
        return_attention_mask=True,
        **kwargs,
    ):
        documents = [text] if isinstance(text, str) else text
        encoded = []
        for document in documents:
            ids = [2 + (i % 97) for i, _ in enumerate((document or "").split())]
            if truncation and max_length is not None:
                ids = ids[:max_length]
            encoded.append(ids)
        return {"input_ids": encoded[0] if isinstance(text, str) else encoded}


def _per_row_text_rows(append_eos: bool) -> list[dict]:
    process_row = build_text_row_processor(_WordTokenizer(), max_length=16, append_eos=append_eos, truncate=True)
    return [row for row in (process_row({"text": text}) for text in _TEXTS) if is_valid_example(row)]


@pytest.mark.parametrize("append_eos", [True, False], ids=["eos", "no-eos"])
def test_the_text_bake_drops_rejected_rows_without_a_filter_pass(append_eos, tmp_path, monkeypatch):
    """A whitespace document with no EOS tokenizes to nothing and is still refused: the drop reads the finished row's
    validity, not the source text's, and the map never leaves a rejection row for a second scan."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    dataset = Dataset.from_list([{"text": text} for text in _TEXTS])
    config = PreprocessingConfig(
        model_name_or_path="fake/text-bake-tokenizer",
        mode="text",
        max_length=16,
        append_eos=append_eos,
        pack_sequences=False,
        num_proc=2,
    )

    def forbid_filter(*args, **kwargs):
        raise AssertionError("the text bake ran a rejected-row filter after the map")

    monkeypatch.setattr(tokenization, "coordinated_filter", forbid_filter)
    tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    expected = _per_row_text_rows(append_eos)
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    assert tokenized["input_ids"] == [row["input_ids"] for row in expected]
    assert tokenized["attention_mask"] == [row["attention_mask"] for row in expected]


def test_the_text_bake_reports_its_rejections_with_no_filter_pass(tmp_path, monkeypatch, caplog):
    """The drop count still comes from the map's input, so the INFO line and the high-rejection WARNING are unchanged."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    dataset = Dataset.from_list([{"text": ""}, {"text": None}, {"text": "one"}, {"text": "two"}])
    config = PreprocessingConfig(model_name_or_path="fake/text-bake-tokenizer", mode="text", max_length=16, num_proc=1)
    monkeypatch.setattr(
        tokenization,
        "coordinated_filter",
        lambda *args, **kwargs: pytest.fail("the text bake ran a rejected-row filter after the map"),
    )
    caplog.set_level(logging.INFO, logger="halo.data.pipeline.rejected_rows")

    tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    assert len(tokenized) == 2
    assert "Filtered out 2/4 examples (50.0%)" in caplog.text
    assert "A rejection rate this high usually means a config bug" in caplog.text


def test_an_all_rejected_text_split_refuses_without_a_filter_pass(tmp_path, monkeypatch):
    """The map drops every row, so the refusal counts the input's rows and still names the config cause, not a filter."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    dataset = Dataset.from_list([{"text": ""}, {"text": None}, {"text": ""}])
    config = PreprocessingConfig(model_name_or_path="fake/text-bake-tokenizer", mode="text", max_length=16, num_proc=1)
    monkeypatch.setattr(
        tokenization,
        "coordinated_filter",
        lambda *args, **kwargs: pytest.fail("the text bake ran a rejected-row filter after the map"),
    )

    with pytest.raises(ValueError, match=r"Every example in the 'train' split was dropped.*\(3 → 0\).*text_field"):
        tokenize_dataset(dataset, _WordTokenizer(), config)


def test_a_worker_shard_with_no_kept_row_keeps_the_output_schema(tmp_path, monkeypatch):
    """An all-rejected map shard writes no row at all; the token columns still come from the real shard, not a null
    schema left by the empty one."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))
    dataset = Dataset.from_list([{"text": ""} for _ in range(300)] + [{"text": "kept"} for _ in range(50)])
    config = PreprocessingConfig(model_name_or_path="fake/text-bake-tokenizer", mode="text", max_length=16, num_proc=2)

    tokenized = tokenize_dataset(dataset, _WordTokenizer(), config)

    assert len(tokenized) == 50
    assert tokenized.column_names == ["input_ids", "attention_mask"]
    for column in ("input_ids", "attention_mask"):
        arrow_type = tokenized.data.schema.field(column).type
        assert pa.types.is_list(arrow_type) or pa.types.is_large_list(arrow_type)
        assert pa.types.is_integer(arrow_type.value_type)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
