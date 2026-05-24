from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

factory = StemmerFactory()
stemmer = factory.create_stemmer()


def stem_tokens(tokens: list[str]) -> list[str]:
    return [
        stemmer.stem(token)
        for token in tokens
    ]
