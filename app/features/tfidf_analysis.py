
# Analisis TF-IDF:
# Commit 11 (Karin) — TF-IDF analysis & comparison

from __future__ import annotations

from typing import Any

from pyspark.ml.feature import BucketedRandomProjectionLSH, Normalizer
from pyspark.ml.linalg import SparseVector
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window

# Scalable cosine similarity via LSH. We L2-normalize the TF-IDF vectors so that
# Euclidean distance maps to cosine: for unit vectors ||a-b||^2 = 2 - 2*cos,
# i.e. cos = 1 - dist^2 / 2. BucketedRandomProjectionLSH then approximates the
# near-neighbour pairs without the O(n^2) all-pairs blowup that overflows the
# Mongo doc / JSON response at large corpora.
_LSH_BUCKET_LENGTH = 2.0
_LSH_NUM_HASH_TABLES = 3
_LSH_DISTANCE_THRESHOLD = 1.4142  # ~sqrt(2): keeps pairs with cosine >= ~0
_SIMILARITY_TOP_K = 10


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
                "tfidf": round(tfidf_scores.get(term, 0.0), 6),
                "bow": int(round(bow_scores.get(term, 0.0))),
            }
        )

    result.sort(
        key=lambda x: x["tfidf"],
        reverse=True,
    )

    return result


def compute_similarity(
    tfidf_df: DataFrame,
    *,
    top_k: int = _SIMILARITY_TOP_K,
) -> list[dict[str, Any]]:
    """
    Top-K dokumen paling mirip per dokumen, berbasis cosine similarity.

    Memakai Spark BucketedRandomProjectionLSH (approxSimilarityJoin) di atas
    vektor TF-IDF yang sudah dinormalisasi L2, sehingga skalabel ke korpus besar
    tanpa menghitung seluruh pasangan O(n^2).
    """

    base = tfidf_df.select("id_str", "tfidf_vector").filter(
        F.col("tfidf_vector").isNotNull()
    )

    normalizer = Normalizer(
        inputCol="tfidf_vector",
        outputCol="norm_vector",
        p=2.0,
    )
    normed = normalizer.transform(base).cache()

    try:
        lsh = BucketedRandomProjectionLSH(
            inputCol="norm_vector",
            outputCol="hashes",
            bucketLength=_LSH_BUCKET_LENGTH,
            numHashTables=_LSH_NUM_HASH_TABLES,
        )
        model = lsh.fit(normed)

        joined = model.approxSimilarityJoin(
            normed,
            normed,
            _LSH_DISTANCE_THRESHOLD,
            distCol="euclidean",
        )

        pairs = (
            joined.select(
                F.col("datasetA.id_str").alias("doc_1"),
                F.col("datasetB.id_str").alias("doc_2"),
                F.col("euclidean"),
            )
            .filter(F.col("doc_1") != F.col("doc_2"))
            .withColumn(
                "similarity",
                # cosine = 1 - dist^2 / 2; clamp ke [0, 1] untuk drift float.
                F.greatest(
                    F.lit(0.0),
                    F.least(
                        F.lit(1.0),
                        F.lit(1.0) - (F.col("euclidean") ** 2) / F.lit(2.0),
                    ),
                ),
            )
        )

        window = Window.partitionBy("doc_1").orderBy(F.col("similarity").desc())
        ranked = pairs.withColumn(
            "rank", F.row_number().over(window)
        ).filter(F.col("rank") <= top_k)

        rows = ranked.orderBy(F.col("similarity").desc()).collect()
    finally:
        normed.unpersist()

    return [
        {
            "post_a": row.doc_1,
            "post_b": row.doc_2,
            "score": round(float(row.similarity), 6),
        }
        for row in rows
    ]

