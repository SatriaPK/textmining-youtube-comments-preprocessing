# Word2Vec training & similarity utilities
# Commit 12 (Karin) — Word2Vec: training dan similarity

from __future__ import annotations

from pathlib import Path
from typing import Optional

from gensim.models import Word2Vec

DEFAULT_MODEL_PATH = "data/models/word2vec.model"


def train_word2vec(
    sentences: list[list[str]],
    vector_size: int = 100,
    window: int = 5,
    min_count: int = 1,
    workers: int = 4,
    sg: int = 1,
    save_path: Optional[str] = DEFAULT_MODEL_PATH,
) -> Word2Vec:
    """
    Train model Word2Vec dari tokenized sentences.

    Parameters
    ----------
    sentences : list[list[str]]
        List kalimat yang sudah ditokenisasi.
    vector_size : int
        Dimensi vector embedding.
    window : int
        Context window size.
    min_count : int
        Minimal frekuensi kata agar masuk vocabulary.
    workers : int
        Jumlah thread worker.
    sg : int
        1 = Skip-Gram
        0 = CBOW
    save_path : str | None
        Path penyimpanan model.
    """

    if not sentences:
        raise ValueError("Sentences tidak boleh kosong")

    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=min_count,
        workers=workers,
        sg=sg,
    )

    if save_path is not None:
        save_model(model, save_path)

    return model


def get_similar_words(
    model: Word2Vec,
    word: str,
    topn: int = 10,
) -> list[tuple[str, float]]:
    """
    Ambil kata yang paling mirip berdasarkan cosine similarity.
    """

    if word not in model.wv:
        return []

    results = model.wv.most_similar(
        positive=[word],
        topn=topn,
    )

    return [
        (term, float(score))
        for term, score in results
    ]


def save_model(
    model: Word2Vec,
    path: str = DEFAULT_MODEL_PATH,
) -> None:
    """
    Simpan model Word2Vec ke file.
    """

    model_path = Path(path)

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    model.save(str(model_path))


def load_model(
    path: str = DEFAULT_MODEL_PATH,
) -> Word2Vec:
    """
    Load model Word2Vec yang sudah disimpan.
    """

    model_path = Path(path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak ditemukan: {path}"
        )

    return Word2Vec.load(str(model_path))
