from nltk.corpus import stopwords

STOPWORDS = set(stopwords.words("indonesian"))


def remove_stopwords(tokens: list[str]) -> list[str]:
    return [
        token
        for token in tokens
        if token.lower() not in STOPWORDS
    ]

