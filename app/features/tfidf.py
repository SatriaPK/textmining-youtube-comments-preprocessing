# TF / IDF / TF-IDF komputasi via Spark MLlib (CountVectorizer + IDF).
# Commit 9 (Satria) — TF calculator dengan mode raw_count & log_norm.
# Commit 10 (Satria) — IDF (smooth & standard) + compute_tfidf full pipeline.

from __future__ import annotations

import math
from typing import Literal, Optional

from pyspark.ml.feature import CountVectorizerModel
from pyspark.ml.linalg import SparseVector, VectorUDT
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.types import ArrayType, FloatType

from app.features.vocabulary import fit_count_vectorizer

TFMode = Literal["raw_count", "log_norm"]
IDFMode = Literal["smooth", "standard"]

TFIDF_COLUMNS = [
    "id_str",
    "tokens_stemmed",
    "tf_vector",
    "idf_vector",
    "tfidf_vector",
    "vocabulary",
]


def _log_norm(v):
    if v is None:
        return None
    values = [1.0 + math.log(x) if x > 0 else 0.0 for x in v.values]
    return SparseVector(v.size, list(v.indices), values)


_log_norm_udf = F.udf(_log_norm, VectorUDT())


def compute_tf(
    df: DataFrame,
    token_col: str,
    *,
    mode: TFMode = "raw_count",
    cv_model: Optional[CountVectorizerModel] = None,
) -> tuple[DataFrame, CountVectorizerModel]:
    if cv_model is None:
        cv_model = fit_count_vectorizer(df, token_col)

    tf_df = cv_model.transform(df)

    if mode == "log_norm":
        tf_df = tf_df.withColumn("tf_vector", _log_norm_udf("tf_vector"))
    elif mode != "raw_count":
        raise ValueError(f"Unknown TF mode: {mode!r}")

    return tf_df, cv_model


def _document_frequency(tf_df: DataFrame, vocab_size: int) -> list[int]:
    def fold_partition(rows):
        local = [0] * vocab_size
        for row in rows:
            vec = row.tf_vector
            if vec is None:
                continue
            for idx, val in zip(vec.indices, vec.values):
                if val > 0:
                    local[idx] += 1
        yield local

    partials = tf_df.select("tf_vector").rdd.mapPartitions(fold_partition).collect()
    total = [0] * vocab_size
    for chunk in partials:
        for i, count in enumerate(chunk):
            total[i] += count
    return total


def compute_idf(
    df_counts: list[int],
    num_docs: int,
    *,
    mode: IDFMode = "smooth",
) -> list[float]:
    if mode == "smooth":
        return [math.log((num_docs + 1.0) / (df + 1.0)) for df in df_counts]
    if mode == "standard":
        return [math.log(num_docs / df) if df > 0 else 0.0 for df in df_counts]
    raise ValueError(f"Unknown IDF mode: {mode!r}")


def _apply_idf(tf_vec: Optional[SparseVector], idf: list[float]) -> Optional[SparseVector]:
    if tf_vec is None:
        return None
    indices = list(tf_vec.indices)
    values = [float(val * idf[idx]) for idx, val in zip(tf_vec.indices, tf_vec.values)]
    return SparseVector(tf_vec.size, indices, values)


def compute_tfidf(
    df: DataFrame,
    token_col: str,
    *,
    tf_mode: TFMode = "raw_count",
    idf_mode: IDFMode = "smooth",
) -> DataFrame:
    tf_df, cv_model = compute_tf(df, token_col, mode=tf_mode)
    vocab = list(cv_model.vocabulary)
    vocab_size = len(vocab)
    num_docs = tf_df.count()

    df_counts = _document_frequency(tf_df, vocab_size)
    idf_values = compute_idf(df_counts, num_docs, mode=idf_mode)

    spark = tf_df.sparkSession
    bcast_idf = spark.sparkContext.broadcast(idf_values)
    apply_idf_udf = F.udf(
        lambda v: _apply_idf(v, bcast_idf.value),
        VectorUDT(),
    )

    out = tf_df.withColumn("tfidf_vector", apply_idf_udf("tf_vector"))
    out = out.withColumn(
        "idf_vector",
        F.array(*[F.lit(float(x)) for x in idf_values]).cast(ArrayType(FloatType())),
    )
    out = out.withColumn(
        "vocabulary",
        F.array(*[F.lit(t) for t in vocab]),
    )

    if token_col != "tokens_stemmed":
        out = out.withColumnRenamed(token_col, "tokens_stemmed")

    return out.select(*TFIDF_COLUMNS)
