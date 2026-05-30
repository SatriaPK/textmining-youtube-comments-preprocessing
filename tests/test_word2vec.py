from pathlib import Path

import pytest

from app.features.word2vec import (
    train_word2vec,
    get_similar_words,
    save_model,
    load_model,
)


@pytest.fixture
def sample_sentences():
    return [
        ["dolar", "naik", "rupiah"],
        ["rupiah", "melemah", "dolar"],
        ["harga", "emas", "naik"],
        ["bitcoin", "crypto", "naik"],
    ]


def test_train_word2vec(sample_sentences):
    model = train_word2vec(
        sample_sentences,
        vector_size=50,
        save_path=None,
    )

    assert model is not None
    assert "dolar" in model.wv
    assert "rupiah" in model.wv


def test_train_word2vec_empty_sentences():
    with pytest.raises(ValueError):
        train_word2vec([])


def test_get_similar_words(sample_sentences):
    model = train_word2vec(
        sample_sentences,
        save_path=None,
    )

    result = get_similar_words(
        model,
        "dolar",
        topn=3,
    )

    assert isinstance(result, list)

    if len(result) > 0:
        word, score = result[0]

        assert isinstance(word, str)
        assert isinstance(score, float)


def test_get_similar_words_unknown_word(sample_sentences):
    model = train_word2vec(
        sample_sentences,
        save_path=None,
    )

    result = get_similar_words(
        model,
        "unknownword",
    )

    assert result == []


def test_save_and_load_model(sample_sentences, tmp_path):
    model = train_word2vec(
        sample_sentences,
        save_path=None,
    )

    model_path = tmp_path / "word2vec.model"

    save_model(
        model,
        str(model_path),
    )

    assert Path(model_path).exists()

    loaded_model = load_model(
        str(model_path),
    )

    assert loaded_model is not None
    assert "dolar" in loaded_model.wv