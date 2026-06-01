# PySpark pipeline: wrap cleaning (+ slang norm) sebagai UDF.
# Output schema sesuai DESIGN.md bagian Preprocessed.
# Stage tokenizer/stemmer ditambahkan Karin di Commit 8 (Fase 3B).

from __future__ import annotations

import logging
from typing import Optional, Union

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.feature import SQLTransformer
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.types import ArrayType, StringType, StructField, StructType

from app.pipeline.cleaning import clean_post, normalize_slang
from app.pipeline.tokenizer import tokenize_nltk, tokenize_spacy, lemmatize_spacy
from app.pipeline.stemmer import stem_tokens

logger = logging.getLogger(__name__)

PREPROCESSED_COLUMNS = [
    "id_str",
    "text",
    "cleaned_text",
    "tokens_nltk",
    "tokens_spacy",
    "tokens_lemma",
    "tokens_stemmed",
]

RAW_SCHEMA = StructType(
    [
        StructField("id_str", StringType(), True),
        StructField("text", StringType(), True),
        StructField("created_at", StringType(), True),
        StructField("username", StringType(), True),
    ]
)


def register_udfs(spark: SparkSession) -> None:
    spark.udf.register("clean_post_udf", clean_post, StringType())
    spark.udf.register(
        "normalize_slang_udf",
        lambda t: normalize_slang(t),
        StringType(),
    )
    spark.udf.register(
    "tokenize_nltk_udf",
    tokenize_nltk,
    ArrayType(StringType())
    )

    spark.udf.register(
        "tokenize_spacy_udf",
        tokenize_spacy,
        ArrayType(StringType())
    )

    spark.udf.register(
        "lemmatize_spacy_udf",
        lemmatize_spacy,
        ArrayType(StringType())
    )

    spark.udf.register(
        "stem_tokens_udf",
        stem_tokens,
        ArrayType(StringType())
    )


def build_pipeline(spark: SparkSession) -> Pipeline:
    register_udfs(spark)
    stages = [
        SQLTransformer(
            statement=(
                "SELECT id_str, text, "
                "normalize_slang_udf(clean_post_udf(text)) AS cleaned_text "
                "FROM __THIS__"
            )
        ),
        SQLTransformer(
            statement=(
                "SELECT id_str, text, cleaned_text, "
                "tokenize_nltk_udf(cleaned_text) AS tokens_nltk, "
                "tokenize_spacy_udf(cleaned_text) AS tokens_spacy, "
                "lemmatize_spacy_udf(cleaned_text) AS tokens_lemma "
                "FROM __THIS__"
            )
        ),
        SQLTransformer(
            statement=(
                "SELECT id_str, text, cleaned_text, tokens_nltk, tokens_spacy, tokens_lemma, "
                "stem_tokens_udf(tokens_nltk) AS tokens_stemmed "
                "FROM __THIS__"
            )
        ),
    ]
    return Pipeline(stages=stages)


def run_pipeline(
    spark: SparkSession,
    df: Union[DataFrame, "object"],
    *,
    pipeline: Optional[Pipeline] = None,
) -> DataFrame:
    sdf = _to_spark_df(spark, df)
    pipe = pipeline if pipeline is not None else build_pipeline(spark)
    model: PipelineModel = pipe.fit(sdf)
    out = model.transform(sdf)
    return out.select(*PREPROCESSED_COLUMNS)


def _to_spark_df(spark: SparkSession, df: Union[DataFrame, "object"]) -> DataFrame:
    if isinstance(df, DataFrame):
        return df.select(
            df["id_str"].cast(StringType()).alias("id_str"),
            df["text"].cast(StringType()).alias("text"),
        )

    # Asumsi pandas DataFrame
    import pandas as pd

    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Tidak bisa konversi tipe {type(df)} ke Spark DataFrame")

    pdf = df.copy()
    pdf["id_str"] = pdf["id_str"].astype(str)
    pdf["text"] = pdf["text"].astype(str)
    return spark.createDataFrame(pdf[["id_str", "text"]])


def get_or_create_spark(app_name: str = "text-mining-pipeline") -> SparkSession:
    import os
    import sys

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    return (
        SparkSession.builder.appName(app_name)
            .master("local[2]")
            .config("spark.driver.memory", "2g")
            .config("spark.executor.memory", "2g")
            .config("spark.python.worker.memory", "256m")
            .config("spark.driver.maxResultSize", "512m")
            .config("spark.sql.shuffle.partitions", "4")
            .config("spark.memory.fraction", "0.6")
            .config("spark.memory.storageFraction", "0.3")
            .config("spark.sql.execution.arrow.pyspark.enabled", "true")
            .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
            .getOrCreate()
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(level=logging.INFO, format="%(levelname)s :: %(message)s")

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.pipeline.crawling import crawl_posts

    query = sys.argv[1] if len(sys.argv) > 1 else ""
    max_n = int(sys.argv[2]) if len(sys.argv) > 2 else 20

    raw = crawl_posts(query=query, max_results=max_n)
    print(f"[smoke] raw rows={len(raw)}")

    spark = get_or_create_spark()
    try:
        preprocessed = run_pipeline(spark, raw)
        print(f"[smoke] preprocessed schema: {preprocessed.columns}")
        preprocessed.show(5, truncate=80)
    finally:
        spark.stop()