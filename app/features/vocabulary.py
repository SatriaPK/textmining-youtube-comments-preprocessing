# Vocabulary builder via Spark MLlib CountVectorizer.
# Output: list[str] terurut sesuai index CountVectorizer (descending term frequency).
# Commit 9 (Satria) — Fase 4A.

from __future__ import annotations

from pyspark.ml.feature import CountVectorizer, CountVectorizerModel
from pyspark.sql import DataFrame


def fit_count_vectorizer(
    df: DataFrame,
    token_col: str,
    *,
    min_df: float = 1.0,
    vocab_size: int = 1 << 18,
    output_col: str = "tf_vector",
) -> CountVectorizerModel:
    cv = CountVectorizer(
        inputCol=token_col,
        outputCol=output_col,
        minDF=min_df,
        vocabSize=vocab_size,
    )
    return cv.fit(df)


def build_vocabulary(
    df: DataFrame,
    token_col: str,
    *,
    min_df: float = 1.0,
    vocab_size: int = 1 << 18,
) -> list[str]:
    model = fit_count_vectorizer(
        df,
        token_col,
        min_df=min_df,
        vocab_size=vocab_size,
    )
    return list(model.vocabulary)
