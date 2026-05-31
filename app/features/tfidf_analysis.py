
# Analisis TF-IDF:
# Commit 11 (Karin) — TF-IDF analysis & comparison

from __future__ import annotations

from typing import Any

from pyspark.ml.feature import BucketedRandomProjectionLSH, Normalizer
from pyspark.ml.linalg import SparseVector, VectorUDT
from pyspark.sql.types import MapType, StringType, FloatType
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.functions import col, explode, sum as _sum

_LSH_BUCKET_LENGTH = 2.0
_LSH_NUM_HASH_TABLES = 3
_LSH_DISTANCE_THRESHOLD = 1.4142  # ~sqrt(2): keeps pairs with cosine >= ~0
_SIMILARITY_TOP_K = 10


def _vector_to_pairs(
    vector: SparseVector,
    vocabulary: list[str],
) -> list[tuple[str, float]]:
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
    spark = tfidf_df.sparkSession
    vocab_broadcast = spark.sparkContext.broadcast(vocabulary)

    def vec_to_scores(vector):
        if vector is None:
            return {}
        vocab = vocab_broadcast.value
        return {
            vocab[int(i)]: float(v)
            for i, v in zip(vector.indices, vector.values)
            if int(i) < len(vocab)
        }

    vec_to_map_udf = F.udf(vec_to_scores, MapType(StringType(), FloatType()))

    # Agregasi sepenuhnya di Spark, tidak ada collect() pada data besar
    rows = (
        tfidf_df
        .select(F.explode(vec_to_map_udf("tfidf_vector")).alias("term", "score"))
        .groupBy("term")
        .agg(F.sum("score").alias("total_score"))
        .orderBy(F.col("total_score").desc())
        .limit(n)
        .collect()   # collect hanya n baris hasil akhir, bukan 10.000 baris
    )

    vocab_broadcast.unpersist()

    return [
        {"term": row["term"], "score": round(row["total_score"], 6)}
        for row in rows
    ]


def compare_bow_tfidf(
    tfidf_df: DataFrame,
    vocabulary: list[str],
) -> list[dict[str, Any]]:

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

