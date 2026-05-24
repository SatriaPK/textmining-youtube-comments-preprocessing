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

from app.features.vocabulary import fit_count_vectorizer

TFMode = Literal["raw_count", "log_norm"]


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
