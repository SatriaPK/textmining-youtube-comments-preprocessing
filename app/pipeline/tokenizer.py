from nltk.tokenize import word_tokenize
import spacy
import re

try:
    nlp = spacy.load("id_core_news_sm")
except:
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
    return _clean_tokens(tokens)


def tokenize_spacy(text: str) -> list[str]:
    doc = nlp(text)
    tokens = [token.text for token in doc]
    return _clean_tokens(tokens)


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