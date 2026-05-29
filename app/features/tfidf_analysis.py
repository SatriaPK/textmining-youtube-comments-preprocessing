
# Analisis TF-IDF:
# Commit 11 (Karin) — TF-IDF analysis & comparison

from __future__ import annotations

from typing import Any

import numpy as np
from pyspark.ml.linalg import SparseVector
from pyspark.sql import DataFrame


def _vector_to_pairs(
    vector: SparseVector,
    vocabulary: list[str],
) -> list[tuple[str, float]]:
    """
    Convert SparseVector menjadi pasangan (term, score).
    """
    pairs = []

    for idx, value in zip(vector.indices, vector.values):
        if idx < len(vocabulary):
            pairs.append((vocabulary[idx], float(value)))

    return pairs


def extract_top_n(
    tfidf_df: DataFrame,
    vocabulary: list[str],
    n: int = 20,
) -> list[dict[str, Any]]:
    """
    Ambil top-N term TF-IDF tertinggi dari seluruh dokumen.
    """

    scores: dict[str, float] = {}

    rows = tfidf_df.select("tfidf_vector").collect()

    for row in rows:
        vector = row.tfidf_vector

        if vector is None:
            continue

        for term, score in _vector_to_pairs(vector, vocabulary):
            scores[term] = scores.get(term, 0.0) + score

    sorted_terms = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True,
    )

    return [
        {
            "term": term,
            "score": round(score, 6),
        }
        for term, score in sorted_terms[:n]
    ]


def compare_bow_tfidf(
    tfidf_df: DataFrame,
    vocabulary: list[str],
) -> list[dict[str, Any]]:
    """
    Bandingkan total Bag-of-Words vs TF-IDF score.
    """

    bow_scores: dict[str, float] = {}
    tfidf_scores: dict[str, float] = {}

    rows = tfidf_df.select(
        "tf_vector",
        "tfidf_vector",
    ).collect()

    for row in rows:
        tf_vector = row.tf_vector
        tfidf_vector = row.tfidf_vector

        if tf_vector is not None:
            for term, score in _vector_to_pairs(tf_vector, vocabulary):
                bow_scores[term] = bow_scores.get(term, 0.0) + score

        if tfidf_vector is not None:
            for term, score in _vector_to_pairs(tfidf_vector, vocabulary):
                tfidf_scores[term] = (
                    tfidf_scores.get(term, 0.0) + score
                )

    result = []

    all_terms = set(vocabulary)

    for term in all_terms:
        result.append(
            {
                "term": term,
                "bow_score": round(bow_scores.get(term, 0.0), 6),
                "tfidf_score": round(tfidf_scores.get(term, 0.0), 6),
            }
        )

    result.sort(
        key=lambda x: x["tfidf_score"],
        reverse=True,
    )

    return result


def _cosine_similarity(a: SparseVector, b: SparseVector) -> float:
    """
    Hitung cosine similarity antar dua SparseVector.
    """

    if a is None or b is None:
        return 0.0

    a_dense = np.array(a.toArray())
    b_dense = np.array(b.toArray())

    denominator = (
        np.linalg.norm(a_dense)
        * np.linalg.norm(b_dense)
    )

    if denominator == 0:
        return 0.0

    similarity = np.dot(a_dense, b_dense) / denominator

    return float(similarity)


def compute_similarity(
    tfidf_df: DataFrame,
) -> list[dict[str, Any]]:
    """
    Hitung cosine similarity antar dokumen berdasarkan TF-IDF vector.
    """

    rows = tfidf_df.select(
        "id_str",
        "tfidf_vector",
    ).collect()

    result = []

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            doc_a = rows[i]
            doc_b = rows[j]

            similarity = _cosine_similarity(
                doc_a.tfidf_vector,
                doc_b.tfidf_vector,
            )

            result.append(
                {
                    "doc_1": doc_a.id_str,
                    "doc_2": doc_b.id_str,
                    "similarity": round(similarity, 6),
                }
            )

    result.sort(
        key=lambda x: x["similarity"],
        reverse=True,
    )

    return result

