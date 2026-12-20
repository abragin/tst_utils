from tst_utils.datasets import (
    BooksDataset, BooksIterableDataset, ChapterDataset, GammaLengthSampler
)
from tst_utils.datasets.chapter_dataset import TOKENIZER_PROBE_SENTENCE
import pandas as pd
import numpy as np
import pytest
from transformers import AutoTokenizer


min_tok_len = 4
avg_tok_len = 7
max_tok_len = 11
max_side_length = 512
author_tags = ['<news>']
model_name_t5 = "ai-forever/ruT5-base"
tokenizer = AutoTokenizer.from_pretrained(model_name_t5)
tokenizer.add_special_tokens({'additional_special_tokens': author_tags})
model_name_gpt = "ai-forever/rugpt3small_based_on_gpt2"
tokenizer_gpt =  AutoTokenizer.from_pretrained(model_name_gpt)
tokenizer_gpt.add_special_tokens({'additional_special_tokens': author_tags})
length_sampler = GammaLengthSampler(
    mean_len = avg_tok_len,
    min_len = min_tok_len,
    max_len = max_tok_len
)


test_df = pd.DataFrame({
'text_ru': [
    'Первый текст - оригинал.',
    'Второй текст - оригинал.',
    'Третий текст - оригинал.',
],
'text_source_opt1': [
    'Первый текст - первая версия.',
    'Второй текст - первая версия.',
    'Третий текст - первая версия.'
],
'text_source_opt2': [
    'Первый текст - вторая версия.',
    'Второй текст - вторая версия.',
    'Третий текст - вторая версия.'
]
})
test_df['author'] = 'News'

def test_with_1_source_col():
    dataset = ChapterDataset(
        test_df,
        tokenizer=tokenizer,
        source_cols = ['text_source_opt1'],
        model_type='T5',
        length_sampler=length_sampler,
        max_side_length=max_side_length
    )
    assert len(dataset) == 2, f"Expected dataset length 2, got {len(dataset)}"
    assert dataset.source_options == [['text_source_opt1']] * 3, "Incorrect `source_options` value"
    assert (dataset.selected_options) == ['text_source_opt1'] * 3, "Unexpected value of select_options"
    dataset.segment_ranges = [(0, 1), (1, 3)]
    source_col = test_df.text_source_opt1
    assert (
        tokenizer.decode(dataset[0]['input_ids']) == "<news> " + ' '.join(source_col[0:1]) + "</s>"
    ), "Incorrect source input_ids values"
    assert (tokenizer.decode(dataset[1]['labels']) == ' '.join(test_df.text_ru[1:3]) + "</s>")

def test_with_2_source_cols_but_1_empty():
    df = test_df.copy()
    df['text_source_opt1'] = ''
    dataset = ChapterDataset(
        df,
        tokenizer=tokenizer,
        source_cols = ['text_source_opt1', 'text_source_opt2'],
        model_type='T5',
        length_sampler=length_sampler,
        max_side_length=max_side_length
    )

    assert len(dataset) == 2, f"Expected dataset length 2, got {len(dataset)}"
    assert dataset.source_options == [['text_source_opt2']] * 3, "Incorrect `source_options` value"
    assert (dataset.selected_options) == ['text_source_opt2'] * 3, "Unexpected value of select_options"
    dataset.segment_ranges = [(0, 2), (2, 3)]
    source_col = test_df.text_source_opt2
    assert (
        tokenizer.decode(dataset[0]['input_ids']) == "<news> " +  ' '.join(source_col[0:2]) + "</s>"
    ), "Incorrect source input_ids values"
    assert (tokenizer.decode(dataset[1]['labels']) == ' '.join(test_df.text_ru[2:3]) + "</s>")

def test_with_2_source_cols():
    dataset = ChapterDataset(
        test_df,
        tokenizer=tokenizer,
        source_cols = ['text_source_opt1', 'text_source_opt2'],
        model_type='T5',
        length_sampler=length_sampler,
        max_side_length=max_side_length
    )
    assert len(dataset) == 2, f"Expected dataset length 2, got {len(dataset)}"
    assert (
        dataset.source_options == [['text_source_opt1', 'text_source_opt2']] * 3
    ), "Incorrect `source_options` value"
    dataset.selected_options = ['text_source_opt1', 'text_source_opt2', 'text_source_opt1']
    dataset.segment_ranges = [(0, 1), (1, 3)]
    expected_source = f"<news> {test_df.text_source_opt2[1]} {test_df.text_source_opt1[2]}</s>"
    assert (
        tokenizer.decode(dataset[1]['input_ids']) == expected_source
    ), "Incorrect source input_ids values"
    assert (tokenizer.decode(dataset[0]['labels']) == ' '.join(test_df.text_ru[0:1]) + "</s>")

def test_with_2_source_cols_but_some_recs_are_empty():
    df = test_df.copy()
    df.loc[0,'text_source_opt1'] = ''
    df.loc[1,'text_source_opt2'] = ''

    dataset = ChapterDataset(
        df,
        tokenizer=tokenizer,
        model_type='T5',
        source_cols = ['text_source_opt1', 'text_source_opt2'],
        length_sampler=length_sampler,
        max_side_length=max_side_length
    )

    assert len(dataset) == 2, f"Expected dataset length 2, got {len(dataset)}"
    assert dataset.source_options == [
        ['text_source_opt2'],
        ['text_source_opt1'],
        ['text_source_opt1', 'text_source_opt2']
    ], "Incorrect `source_options` value"
    dataset.selected_options = ['text_source_opt2', 'text_source_opt1', 'text_source_opt1']    
    dataset.segment_ranges = [(0, 1), (1, 3)]
    expected_source = f"<news> {test_df.text_source_opt1[1]} {test_df.text_source_opt1[2]}</s>"
    assert (
        tokenizer.decode(dataset[1]['input_ids']) == expected_source
    ), "Incorrect source input_ids values"
    assert (tokenizer.decode(dataset[0]['labels']) == ' '.join(test_df.text_ru[0:1]) + "</s>")

def test_with_2_source_cols_some_recs_are_empty_and_gpt_model_type():
    df = test_df.copy()
    df.loc[0,'text_source_opt1'] = ''
    df.loc[1,'text_source_opt2'] = ''

    dataset = ChapterDataset(
        df,
        tokenizer=tokenizer_gpt,
        model_type='GPT',
        source_cols = ['text_source_opt1', 'text_source_opt2'],
        length_sampler=length_sampler,
        max_side_length=max_side_length
    )

    dataset.selected_options = ['text_source_opt2', 'text_source_opt1', 'text_source_opt1']    
    dataset.segment_ranges = [(0, 1), (1, 3)]
    expected_input = (
        f"{test_df.text_source_opt1[1]} {test_df.text_source_opt1[2]} <news> " +
        ' '.join(test_df.text_ru[1:3]) + tokenizer_gpt.eos_token
    )
    assert (
        tokenizer_gpt.decode(dataset[1]['input_ids']) == expected_input
    ), "Incorrect source input_ids values for GPT model type"


def test_max_side_length():
    dataset = ChapterDataset(
        test_df,
        tokenizer=tokenizer,
        source_cols = ['text_source_opt1', 'text_source_opt2'],
        model_type = 'T5',
        length_sampler=length_sampler,
        max_side_length=11
    )
    dataset.segment_ranges = [(0, 2), (2, 3)]
    item = dataset[0]
    assert len(item['input_ids']) == 11, 'expected length of input_ids to be equal to 11'
    assert len(item['labels']) == 11, 'expected length of labels to be equal to 11'
    assert len(item['attention_mask']) == 11, 'expected length of attention_mask to be equal to 11'

def test_old_max_length_kwarg_raises():
    # The per-side limit was renamed max_length -> max_side_length; the old
    # kwarg must hard-fail with an informative ValueError (no silent shim).
    with pytest.raises(ValueError, match="max_side_length"):
        ChapterDataset(
            test_df,
            tokenizer=tokenizer,
            source_cols=['text_source_opt1'],
            model_type='T5',
            length_sampler=length_sampler,
            max_length=512,
        )

def test_max_side_length_required():
    # Omitting the per-side limit entirely must also fail clearly.
    with pytest.raises(ValueError, match="max_side_length"):
        ChapterDataset(
            test_df,
            tokenizer=tokenizer,
            source_cols=['text_source_opt1'],
            model_type='T5',
            length_sampler=length_sampler,
        )

def test_t5_with_style_vector():
    style_vector = np.random.rand(64).astype(np.float32)
    dataset = ChapterDataset(
        test_df,
        tokenizer=tokenizer,
        source_cols=['text_source_opt1'],
        model_type='T5',
        length_sampler=length_sampler,
        max_side_length=max_side_length,
        style_vector=style_vector
    )
    dataset.segment_ranges = [(0, 2)]
    item = dataset[0]
    assert 'style' in item, "Missing 'style' in T5 dataset item"
    assert np.allclose(item['style'], style_vector), "Style vector mismatch in T5"
    decoded_input = tokenizer.decode(item['input_ids'])
    expected_source = f"{test_df.text_source_opt1[0]} {test_df.text_source_opt1[1]}</s>"
    assert decoded_input.endswith("</s>"), "Missing separator token in T5 input"
    assert (
        decoded_input == expected_source
    ), "Incorrect source input_ids values"
    decoded_labels = tokenizer.decode(item['labels'])
    expected_target = ' '.join(test_df.text_ru[0:2]) + "</s>"
    assert decoded_labels.endswith("</s>"), "Missing separator token in T5 label"
    assert (
        decoded_labels == expected_target
    ), "Incorrect target labels values"

def test_gpt_with_style_vector():
    style_vector = np.random.rand(64).astype(np.float32)
    dataset = ChapterDataset(
        test_df,
        tokenizer=tokenizer_gpt,
        source_cols=['text_source_opt2'],
        model_type='GPT',
        length_sampler=length_sampler,
        max_side_length=max_side_length,
        style_vector=style_vector
    )
    dataset.segment_ranges = [(0, 3)]
    item = dataset[0]
    assert 'style' in item, "Missing 'style' in GPT dataset item"
    assert np.allclose(item['style'], style_vector), "Style vector mismatch in GPT"
    decoded = tokenizer_gpt.decode(item['input_ids'])
    expected_input = (
        ' '.join(test_df.text_source_opt2[0:3])
        + "</s>"
        + ' '.join(test_df.text_ru[0:3])
        + "</s>"
    )
    assert decoded.count("</s>") >= 1 or decoded.endswith("</s>"), "Expected separator token in GPT input"
    assert (
        decoded == expected_input
    ), "Incorrect source input_ids values"


# ---- tokenizer / model_type guard --------------------------------------
# The two tokenizers used across the repository: ruT5 ends a sentence with EOS,
# rugpt3small does not. Both have EOS id 2, so only the EOS tail tells them apart.
chapter_kwargs = dict(
    source_cols=['text_source_opt1'],
    length_sampler=length_sampler,
    max_side_length=max_side_length,
)
books_df = test_df.assign(title='Book', chapter_pos=0)


def fresh_tokenizer(model_name):
    # no author tags, unlike the module-level tokenizers
    return AutoTokenizer.from_pretrained(model_name)


def test_probe_sentence_ends_with_eos_only_for_the_t5_tokenizer():
    for model_name, expected in [(model_name_t5, True), (model_name_gpt, False)]:
        tok = fresh_tokenizer(model_name)
        assert (tok.encode(TOKENIZER_PROBE_SENTENCE)[-1] == tok.eos_token_id) is expected
        assert tok.eos_token_id == 2


@pytest.mark.parametrize("with_tags", [True, False])
@pytest.mark.parametrize("model_name, model_type", [
    (model_name_t5, 'T5'), (model_name_gpt, 'GPT'),
])
def test_matching_pairs_pass_with_and_without_author_tags(model_name, model_type, with_tags):
    tok = fresh_tokenizer(model_name)
    if with_tags:
        tok.add_special_tokens({'additional_special_tokens': author_tags})
    ChapterDataset(test_df, tokenizer=tok, model_type=model_type, **chapter_kwargs)


def test_gpt2_tokenizer_with_t5_model_type_raises():
    with pytest.raises(ValueError) as exc:
        ChapterDataset(test_df, tokenizer=tokenizer_gpt, model_type='T5', **chapter_kwargs)
    message = str(exc.value)
    assert model_name_gpt in message and "model_type='T5'" in message
    assert "last real token" in message and "no separator" in message


def test_t5_tokenizer_with_gpt_model_type_raises():
    with pytest.raises(ValueError) as exc:
        ChapterDataset(test_df, tokenizer=tokenizer, model_type='GPT', **chapter_kwargs)
    message = str(exc.value)
    assert model_name_t5 in message and "model_type='GPT'" in message
    assert "EOS id stands inside the sequence" in message


def test_keyword_restores_the_old_mismatched_behaviour():
    # This is the build that the deliberate call sites reproduce: the last id of
    # each sentence is cut and the sentences are joined with no separator.
    dataset = ChapterDataset(
        test_df, tokenizer=tokenizer_gpt, model_type='T5',
        allow_tokenizer_mismatch=True, **chapter_kwargs
    )
    dataset.segment_ranges = [(0, 3)]
    assert tokenizer_gpt.decode(dataset[0]['labels'], skip_special_tokens=True) == (
        'Первый текст - оригиналВторой текст - оригиналТретий текст - оригинал'
    )


@pytest.mark.parametrize("allow_tokenizer_mismatch", [False, True])
def test_tokenizer_without_eos_raises_even_with_the_keyword(allow_tokenizer_mismatch):
    tok = fresh_tokenizer(model_name_gpt)  # a fresh one: the special-token map is shared by copies
    tok.eos_token = None
    assert tok.eos_token_id is None
    with pytest.raises(ValueError, match="no `eos_token_id`"):
        ChapterDataset(
            test_df, tokenizer=tok, model_type='GPT',
            allow_tokenizer_mismatch=allow_tokenizer_mismatch, **chapter_kwargs
        )


@pytest.mark.parametrize("cls", [BooksDataset, BooksIterableDataset])
def test_books_wrappers_pass_the_keyword_through(cls):
    kwargs = dict(
        tokenizer=tokenizer_gpt, source_cols=['text_source_opt1'], model_type='T5',
        length_sampler=length_sampler, max_side_length=max_side_length,
    )
    with pytest.raises(ValueError, match="does not end an encoded sentence"):
        cls(books_df, **kwargs)
    cls(books_df, allow_tokenizer_mismatch=True, **kwargs)


@pytest.mark.parametrize("cls", [BooksDataset, BooksIterableDataset])
def test_books_wrappers_pass_target_col_through(cls):
    # Before 2026-12-20 BooksDataset dropped target_col, so ChapterDataset
    # always read 'text_ru' and a frame without that column raised KeyError.
    renamed_df = books_df.rename(columns={'text_ru': 'text_target'})
    ds = cls(
        renamed_df, tokenizer=tokenizer, source_cols=['text_source_opt1'],
        model_type='T5', length_sampler=length_sampler,
        max_side_length=max_side_length, target_col='text_target',
    )
    books_ds = ds.books_dataset if cls is BooksIterableDataset else ds
    for chapter_ds in books_ds.chapter_datasets:
        assert chapter_ds.target_col == 'text_target'
        assert chapter_ds.texts_target == books_df['text_ru'].tolist()
