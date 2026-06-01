import math

import pytest
from pyspark.ml.linalg import SparseVector
from pyspark.sql import SparkSession

from app.features.tfidf import (
    TFIDF_COLUMNS,
    compute_idf,
    compute_tf,
    compute_tfidf,
)
from app.features.vocabulary import build_vocabulary


@pytest.fixture(scope="module")
def spark():
    s = (
        SparkSession.builder.master("local[2]")
        .appName("test-tfidf")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    yield s
    s.stop()


@pytest.fixture
def sample_df(spark):
    return spark.createDataFrame(
        [
            ("1", ["ayam", "goreng", "enak"]),
            ("2", ["goreng", "enak", "sekali"]),
            ("3", ["ayam", "bakar", "pedas"]),
        ],
        ["id_str", "tokens_stemmed"],
    )


def test_build_vocabulary_sorted_by_frequency(sample_df):
    vocab = build_vocabulary(sample_df, "tokens_stemmed")
    assert isinstance(vocab, list)
    assert set(vocab) == {"ayam", "goreng", "enak", "sekali", "bakar", "pedas"}
    top3 = set(vocab[:3])
    assert top3 == {"ayam", "goreng", "enak"}


def test_compute_tf_raw_count(sample_df):
    tf_df, cv_model = compute_tf(sample_df, "tokens_stemmed", mode="raw_count")
    assert "tf_vector" in tf_df.columns
    row = tf_df.filter("id_str = '1'").collect()[0]
    vec = row.tf_vector
    assert isinstance(vec, SparseVector)
    assert sum(vec.values) == 3.0


def test_compute_tf_log_norm_monotonic(spark):
    df = spark.createDataFrame(
        [("1", ["ayam", "ayam", "ayam", "goreng"])],
        ["id_str", "tokens_stemmed"],
    )
    raw_df, cv = compute_tf(df, "tokens_stemmed", mode="raw_count")
    log_df, _ = compute_tf(df, "tokens_stemmed", mode="log_norm", cv_model=cv)
    raw = raw_df.collect()[0].tf_vector
    log = log_df.collect()[0].tf_vector
    assert max(log.values) == pytest.approx(1.0 + math.log(3), rel=1e-6)
    assert max(log.values) < max(raw.values)


def test_compute_tf_invalid_mode(sample_df):
    with pytest.raises(ValueError):
        compute_tf(sample_df, "tokens_stemmed", mode="weird")  # type: ignore[arg-type]


def test_compute_idf_smooth_vs_standard():
    smooth = compute_idf([2], num_docs=5, mode="smooth")
    standard = compute_idf([2], num_docs=5, mode="standard")
    assert smooth[0] == pytest.approx(math.log(6 / 3), rel=1e-6)
    assert standard[0] == pytest.approx(math.log(5 / 2), rel=1e-6)


def test_compute_idf_standard_zero_df():
    assert compute_idf([0], num_docs=5, mode="standard") == [0.0]


def test_compute_idf_invalid_mode():
    with pytest.raises(ValueError):
        compute_idf([1, 2], num_docs=5, mode="oops")  # type: ignore[arg-type]


def test_compute_tfidf_schema(sample_df):
    out, vocab, idf_values = compute_tfidf(sample_df, "tokens_stemmed")
    assert out.columns == TFIDF_COLUMNS
    schema_map = {f.name: f.dataType.simpleString() for f in out.schema.fields}
    assert schema_map["id_str"] == "string"
    assert schema_map["tokens_stemmed"] == "array<string>"
    assert schema_map["tf_vector"] == "vector"
    assert schema_map["tfidf_vector"] == "vector"
    assert isinstance(vocab, list)
    assert all(isinstance(v, str) for v in vocab)
    assert isinstance(idf_values, list)
    assert len(idf_values) == len(vocab)
    assert all(isinstance(v, float) for v in idf_values)


def test_compute_tfidf_values(sample_df):
    out, vocab, idf_vec = compute_tfidf(
        sample_df, "tokens_stemmed", idf_mode="standard"
    )
    rows = out.collect()

    for r in rows:
        tf = r.tf_vector
        tfidf = r.tfidf_vector
        assert list(tf.indices) == list(tfidf.indices)
        for idx, tf_val, tfidf_val in zip(tf.indices, tf.values, tfidf.values):
            assert tfidf_val == pytest.approx(tf_val * idf_vec[idx], rel=1e-5)
