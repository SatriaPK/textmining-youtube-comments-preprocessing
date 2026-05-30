import os
import sys
import pytest

os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

from pyspark.sql import SparkSession

from app.features.tfidf import compute_tfidf
from app.features.tfidf_analysis import (
    extract_top_n,
    compare_bow_tfidf,
    compute_similarity,
)


@pytest.fixture(scope="module")
def spark():
    s = (
        SparkSession.builder
        .master("local[1]")
        .appName("test-tfidf-analysis")
        .config("spark.sql.shuffle.partitions", "1")
        .config("spark.default.parallelism", "1")
        .config("spark.python.worker.reuse", "false")
        .getOrCreate()
    )

    yield s

    s.stop()


@pytest.fixture
def sample_tfidf_df(spark):
    df = spark.createDataFrame(
        [
            ("1", ["dolar", "naik", "rupiah"]),
            ("2", ["rupiah", "melemah", "dolar"]),
            ("3", ["harga", "emas", "naik"]),
        ],
        ["id_str", "tokens_stemmed"],
    )

    return compute_tfidf(
        df,
        token_col="tokens_stemmed",
    )


def test_extract_top_n(sample_tfidf_df):
    vocabulary = (
        sample_tfidf_df
        .select("vocabulary")
        .first()["vocabulary"]
    )

    result = extract_top_n(
        sample_tfidf_df,
        vocabulary,
        n=5,
    )

    assert isinstance(result, list)
    assert len(result) <= 5

    for item in result:
        assert "term" in item
        assert "score" in item

        assert isinstance(item["term"], str)
        assert isinstance(item["score"], float)


def test_compare_bow_tfidf(sample_tfidf_df):
    vocabulary = (
        sample_tfidf_df
        .select("vocabulary")
        .first()["vocabulary"]
    )

    result = compare_bow_tfidf(
        sample_tfidf_df,
        vocabulary,
    )

    assert isinstance(result, list)
    assert len(result) > 0

    for item in result:
        assert "term" in item
        assert "bow" in item
        assert "tfidf" in item

        assert isinstance(item["term"], str)
        assert isinstance(item["bow"], int)
        assert isinstance(item["tfidf"], float)


def test_compute_similarity(sample_tfidf_df):
    result = compute_similarity(
        sample_tfidf_df,
    )

    assert isinstance(result, list)

    for item in result:
        assert "post_a" in item
        assert "post_b" in item
        assert "score" in item

        assert isinstance(item["post_a"], str)
        assert isinstance(item["post_b"], str)
        assert isinstance(item["score"], float)

        assert 0.0 <= item["score"] <= 1.0


def test_compute_similarity_sorted(sample_tfidf_df):
    result = compute_similarity(
        sample_tfidf_df,
    )

    similarities = [
        item["score"]
        for item in result
    ]

    assert similarities == sorted(
        similarities,
        reverse=True,
    )

