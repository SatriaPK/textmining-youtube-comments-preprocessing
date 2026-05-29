# Flask API endpoint.
# Alur POST /api/process: crawl -> simpan raw lokal -> pipeline -> tfidf,
# persist hasil ke MongoDB di tiap tahap.

from __future__ import annotations

import logging
from typing import Optional

from flask import Blueprint, Flask, jsonify, request
from pyspark.sql import SparkSession

from app.db import mongo
from app.features.tfidf import compute_tfidf
from app.pipeline.crawling import crawl_posts, save_raw_posts
from app.pipeline.spark_pipeline import get_or_create_spark, run_pipeline

logger = logging.getLogger(__name__)

api = Blueprint("api", __name__)

_spark: Optional[SparkSession] = None


def _spark_session() -> SparkSession:
    # Reuse satu SparkSession lintas request (getOrCreate singleton).
    global _spark
    if _spark is None:
        _spark = get_or_create_spark()
    return _spark


@api.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@api.post("/api/process")
def process():
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"status": "error", "message": "field 'query' wajib"}), 400

    max_results = int(body.get("max_results", 100))

    # 1. Crawl mentah + simpan raw ke disk lokal (perbandingan dosen).
    raw_df = crawl_posts(query=query, max_results=max_results)
    raw_path = save_raw_posts(raw_df, query)

    # 2. Pipeline preprocessing.
    spark = _spark_session()
    pre = run_pipeline(spark, raw_df)
    pre.cache()
    rows = pre.collect()
    n_posts = mongo.save_preprocessed(pre, query)

    # 3. TF-IDF + persist (tfidf_docs + vocabulary).
    tfidf_df = compute_tfidf(pre, "tokens_stemmed")
    mongo.save_tfidf(tfidf_df, query)

    # 4. TODO: save_analysis(query, ...) — tunggu tfidf_analysis.py (Karin, Commit 11).

    stages = {
        "raw": [{"id": r.id_str, "text": r.text} for r in rows],
        "cleaned": [{"id": r.id_str, "text": r.cleaned_text} for r in rows],
        "tokens_nltk": [{"id": r.id_str, "tokens": list(r.tokens_nltk or [])} for r in rows],
        "tokens_spacy": [{"id": r.id_str, "tokens": list(r.tokens_spacy or [])} for r in rows],
        "stemmed": [{"id": r.id_str, "tokens": list(r.tokens_stemmed or [])} for r in rows],
    }
    pre.unpersist()

    return jsonify(
        {
            "status": "success",
            "query": query,
            "total_post": n_posts,
            "stages": stages,
            "tfidf": {
                "top_terms": [],
                "bow_comparison": [],
                "wordcloud_data": [],
                "_note": "pending tfidf_analysis.py (Karin, Commit 11)",
            },
            "persisted": {
                "raw_file": str(raw_path),
                "mongo_collections": ["posts", "tfidf_docs", "vocabulary"],
            },
        }
    )


def create_app() -> Flask:
    app = Flask(__name__)
    app.register_blueprint(api)
    return app
