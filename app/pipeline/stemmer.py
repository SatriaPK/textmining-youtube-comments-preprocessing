# stemming sastrawi untuk mengubah kata berimbuhan menjadi kata dasar 
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory # import StemmerFactory dari Sastrawi (library pemrosesan bahasa Indonesia yang populer)

factory = StemmerFactory() # membuat 
stemmer = factory.create_stemmer()


def stem_tokens(tokens: list[str]) -> list[str]:
    return [
        stemmer.stem(token)
        for token in tokens
    ]
