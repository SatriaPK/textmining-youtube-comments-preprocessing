from nltk.tokenize import word_tokenize
import nltk
import spacy
import re

from app.pipeline.normalizer import remove_stopwords

try:
    nltk.data.find("tokenizers/punkt_tab")
except LookupError as exc:
    raise LookupError(
        "NLTK resource 'punkt_tab' tidak ditemukan. Jalankan: "
        "python -c \"import nltk; nltk.download('punkt_tab')\""
    ) from exc

_SPACY_DISABLE = [
    "tok2vec",
    "parser",
    "ner",
    "tagger",
    "lemmatizer",
    "trainable_lemmatizer",
    "attribute_ruler",
    "morphologizer",
]
try:
    nlp = spacy.load("id_core_news_sm", disable=_SPACY_DISABLE)
except OSError:
    nlp = spacy.blank("id")


def _clean_tokens(tokens):
    cleaned = []

    for token in tokens:
        token = token.lower().strip()

        if not re.match(r"^[a-zA-Z]+$", token):
            continue

        cleaned.append(token)

    return cleaned


def tokenize_nltk(text: str) -> list[str]:
    tokens = word_tokenize(text)
    return remove_stopwords(_clean_tokens(tokens))


def tokenize_spacy(text: str) -> list[str]:
    doc = nlp(text)
    tokens = [token.text for token in doc]
    return remove_stopwords(_clean_tokens(tokens))


def tokenize_nltk_batch(texts: list[str]) -> list[list[str]]:
    return [
        remove_stopwords(_clean_tokens(word_tokenize(t or "")))
        for t in texts
    ]


def tokenize_spacy_batch(texts: list[str]) -> list[list[str]]:
    docs = nlp.pipe((t or "" for t in texts), batch_size=64)
    return [
        remove_stopwords(_clean_tokens([tok.text for tok in doc]))
        for doc in docs
    ]


def compare_tokenizers(text: str) -> dict:
    nltk_tokens = tokenize_nltk(text)
    spacy_tokens = tokenize_spacy(text)

    diff = list(
        set(nltk_tokens).symmetric_difference(set(spacy_tokens))
    )

    return {
        "nltk": nltk_tokens,
        "spacy": spacy_tokens,
        "diff": diff
    }