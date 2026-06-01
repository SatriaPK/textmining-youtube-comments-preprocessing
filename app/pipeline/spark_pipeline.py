# PySpark pipeline berbasis pandas_udf (vectorized Arrow UDF).
# Lebih cepat dari Python UDF biasa: serialize per-batch via Arrow, bukan per-row.
# Output schema sesuai DESIGN.md bagian Preprocessed.

from __future__ import annotations

import logging
from typing import Optional, Union

import pandas as pd
from pyspark.ml.feature import NGram
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import col, pandas_udf
from pyspark.sql.types import ArrayType, StringType, StructField, StructType

from app.pipeline.cleaning import clean_post, normalize_slang
from app.pipeline.lang import detect_lang
from app.pipeline.stemmer import stem_tokens_smart
from app.pipeline.tokenizer import (
    lemmatize_spacy_batch,
    tokenize_nltk_batch,
    tokenize_spacy_batch,
)

logger = logging.getLogger(__name__)

PREPROCESSED_COLUMNS = [
    "id_str",
    "text",
    "cleaned_text",
    "lang",
    "tokens_nltk",
    "tokens_spacy",
    "tokens_lemma",
    "tokens_stemmed",
    "tokens_bigram",
]


RAW_SCHEMA = StructType(
    [
        StructField("id_str", StringType(), True),
        StructField("text", StringType(), True),
        StructField("created_at", StringType(), True),
        StructField("username", StringType(), True),
    ]
)


# ---------- pandas_udf wrappers ----------
# Series -> Series. Setiap batch berjalan vectorized di worker.
# Helper batch (tokenize_*_batch, lemmatize_*_batch) sudah ada di tokenizer.py
# dan memanfaatkan nlp.pipe(batch_size=64) untuk SpaCy.

@pandas_udf(StringType())
def clean_post_pudf(s: pd.Series) -> pd.Series:
    return s.fillna("").map(clean_post)


@pandas_udf(StringType())
def normalize_slang_pudf(s: pd.Series, lang: pd.Series) -> pd.Series:
    # Routing per bahasa: id -> slang_dict_id, en -> slang_dict_en, unknown -> skip.
    out = [
        normalize_slang(text, lang=lg)
        for text, lg in zip(s.fillna(""), lang.fillna("id"))
    ]
    return pd.Series(out, index=s.index)


@pandas_udf(ArrayType(StringType()))
def tokenize_nltk_pudf(text: pd.Series, lang: pd.Series) -> pd.Series:
    texts = text.fillna("").tolist()
    langs = lang.fillna("id").tolist()
    return pd.Series(tokenize_nltk_batch(texts, langs), index=text.index)


@pandas_udf(ArrayType(StringType()))
def tokenize_spacy_pudf(text: pd.Series, lang: pd.Series) -> pd.Series:
    texts = text.fillna("").tolist()
    langs = lang.fillna("id").tolist()
    return pd.Series(tokenize_spacy_batch(texts, langs), index=text.index)


@pandas_udf(ArrayType(StringType()))
def lemmatize_spacy_pudf(text: pd.Series, lang: pd.Series) -> pd.Series:
    texts = text.fillna("").tolist()
    langs = lang.fillna("id").tolist()
    return pd.Series(lemmatize_spacy_batch(texts, langs), index=text.index)


@pandas_udf(StringType())
def detect_lang_pudf(s: pd.Series) -> pd.Series:
    return s.fillna("").map(detect_lang)


@pandas_udf(ArrayType(StringType()))
def stem_tokens_pudf(tokens: pd.Series, lang: pd.Series) -> pd.Series:
    out = [
        stem_tokens_smart(list(t) if t is not None else [], lg or "id")
        for t, lg in zip(tokens, lang)
    ]
    return pd.Series(out, index=tokens.index)


def run_pipeline(
    spark: SparkSession,
    df: Union[DataFrame, "object"],
    *,
    pipeline: Optional[object] = None,  # unused, kept for API compat
) -> DataFrame:
    sdf = _to_spark_df(spark, df)
    out = (
        sdf
        # Tahap 1: cleaning (regex murni, lang-agnostic)
        .withColumn("_cleaned_pre", clean_post_pudf(col("text")))
        # Tahap 2: deteksi bahasa dari teks sudah-clean (sebelum slang norm,
        # karena slang dict ID akan merusak kata EN)
        .withColumn("lang", detect_lang_pudf(col("_cleaned_pre")))
        # Tahap 3: slang normalization lang-aware (skip kalau EN)
        .withColumn(
            "cleaned_text",
            normalize_slang_pudf(col("_cleaned_pre"), col("lang")),
        )
        .drop("_cleaned_pre")
        # Tahap 4: tokenisasi + stopword removal lang-aware
        .withColumn("tokens_nltk", tokenize_nltk_pudf(col("cleaned_text"), col("lang")))
        .withColumn("tokens_spacy", tokenize_spacy_pudf(col("cleaned_text"), col("lang")))
        .withColumn("tokens_lemma", lemmatize_spacy_pudf(col("cleaned_text"), col("lang")))
        # Tahap 5: stemming lang-aware (Sastrawi/Porter)
        .withColumn(
            "tokens_stemmed",
            stem_tokens_pudf(col("tokens_nltk"), col("lang")),
        )
    )
    # NGram transformer (n=2) di tokens_stemmed: "kata1 kata2" join string.
    # Init lazy karena butuh SparkContext aktif (Java object).
    ngram_2 = NGram(n=2, inputCol="tokens_stemmed", outputCol="tokens_bigram")
    out = ngram_2.transform(out)
    return out.select(*PREPROCESSED_COLUMNS)


def _to_spark_df(spark: SparkSession, df: Union[DataFrame, "object"]) -> DataFrame:
    if isinstance(df, DataFrame):
        return df.select(
            df["id_str"].cast(StringType()).alias("id_str"),
            df["text"].cast(StringType()).alias("text"),
        )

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
            .config("spark.sql.execution.arrow.maxRecordsPerBatch", "1000")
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
