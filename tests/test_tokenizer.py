from app.pipeline.tokenizer import (
    tokenize_nltk,
    tokenize_spacy,
    compare_tokenizers,
)

from app.pipeline.stemmer import stem_tokens


def test_tokenize_nltk_basic():
    text = "Saya suka makan nasi goreng di Jakarta!!!"

    tokens = tokenize_nltk(text)

    assert isinstance(tokens, list)
    assert "suka" in tokens
    assert "makan" in tokens
    assert "jakarta" in tokens

    # stopword harus hilang
    assert "saya" not in tokens
    assert "di" not in tokens


def test_tokenize_spacy_basic():
    text = "Aku sedang belajar NLP dengan PySpark."

    tokens = tokenize_spacy(text)

    assert isinstance(tokens, list)
    assert "belajar" in tokens
    assert "nlp" in tokens
    assert "pyspark" in tokens


def test_compare_tokenizers():
    text = "Presiden sedang berbicara di televisi."

    result = compare_tokenizers(text)

    assert "nltk" in result
    assert "spacy" in result
    assert "diff" in result

    assert isinstance(result["nltk"], list)
    assert isinstance(result["spacy"], list)
    assert isinstance(result["diff"], list)


def test_remove_punctuation():
    text = "Halo!!! Apa kabar???"

    tokens = tokenize_nltk(text)

    assert "halo" in tokens
    assert "kabar" in tokens

    assert "!!!" not in tokens
    assert "???" not in tokens


def test_stopwords_removed():
    text = "Saya dan kamu sedang berada di rumah"

    tokens = tokenize_nltk(text)

    assert "saya" not in tokens
    assert "dan" not in tokens
    assert "di" not in tokens


def test_stemming_basic():
    tokens = ["berlari", "memakan", "makanan"]

    stemmed = stem_tokens(tokens)

    assert "lari" in stemmed
    assert "makan" in stemmed


def test_empty_text():
    text = ""

    tokens = tokenize_nltk(text)

    assert tokens == []


def test_numbers_removed():
    text = "Saya punya 2 mobil dan 1 motor"

    tokens = tokenize_nltk(text)

    assert "2" not in tokens
    assert "1" not in tokens