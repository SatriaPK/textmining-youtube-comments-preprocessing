# Flask API endpoint.
# Alur POST /api/process: crawl -> simpan raw lokal -> pipeline -> tfidf,
# persist hasil ke MongoDB di tiap tahap.

from __future__ import annotations

import logging
from typing import Optional

from flask import Blueprint, Flask, jsonify, render_template, request
from pyspark.sql import SparkSession

from app.db import mongo
from app.features.tfidf import compute_tfidf
from app.features.tfidf_analysis import (
    compare_bow_tfidf,
    compute_similarity,
    extract_top_n,
)
from app.features.word2vec import get_similar_words, train_word2vec
from app.pipeline.crawling import crawl_posts, save_raw_posts
from app.pipeline.spark_pipeline import get_or_create_spark, run_pipeline

logger = logging.getLogger(__name__)

# Bound analysis outputs so the `analysis` Mongo doc stays under the 16MB BSON
# cap and the JSON response stays usable at scale. compare_bow_tfidf and
# compute_similarity already return descending-sorted lists, so slicing keeps
# the top entries. Proper fix for similarity at 10k = Spark LSH.
ANALYSIS_BOW_TOP_N = 50
ANALYSIS_SIMILARITY_TOP_K = 200
# Word2Vec dilatih in-memory tiap request; cari tetangga semantik untuk
# sejumlah term TF-IDF teratas (pasangan TF-IDF vs Word2Vec untuk laporan).
WORD2VEC_SEED_TERMS = 10
WORD2VEC_TOPN = 10
# Batas atas jumlah komentar per request (requirement dosen: sampai 10k).
MAX_RESULTS_CAP = 10000
# /process cuma kirim halaman pertama stages; sisanya via GET /api/posts.
STAGES_PAGE_SIZE = 100
STAGES_PAGE_MAX = 500

api = Blueprint("api", __name__)

_spark: Optional[SparkSession] = None


def _spark_session() -> SparkSession:
    # Reuse satu SparkSession lintas request (getOrCreate singleton).
    global _spark
    if _spark is None:
        _spark = get_or_create_spark()
    return _spark


def _stages_from_docs(docs: list[dict]) -> dict:
    # Susun struktur `stages` (before/after toggle) dari dokumen preprocessed.
    return {
        "raw": [{"id": d["id_str"], "text": d.get("text")} for d in docs],
        "cleaned": [{"id": d["id_str"], "text": d.get("cleaned_text")} for d in docs],
        "tokens_nltk": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_nltk") or [])} for d in docs
        ],
        "tokens_spacy": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_spacy") or [])} for d in docs
        ],
        "stemmed": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_stemmed") or [])} for d in docs
        ],
    }


@api.get("/")
def index():
    # Serve halaman UI tunggal; rendering hasil di-handle main.js via fetch ke /api/process.
    return render_template("index.html")


@api.get("/api/health")
def health():
    return jsonify({"status": "ok"})


@api.post("/api/process")
def process():
    body = request.get_json(silent=True) or {}
    query = (body.get("query") or "").strip()
    if not query:
        return jsonify({"status": "error", "message": "field 'query' wajib"}), 400

    try:
        max_results = int(body.get("max_results", 100))
        videos_per_query = int(body.get("videos_per_query", 5))
    except (TypeError, ValueError):
        return jsonify(
            {"status": "error", "message": "max_results & videos_per_query harus integer"}
        ), 400

    max_results = max(1, min(max_results, MAX_RESULTS_CAP))
    videos_per_query = max(1, videos_per_query)

    sort = (body.get("sort") or "recent").strip().lower()
    if sort not in ("recent", "popular"):
        return jsonify(
            {"status": "error", "message": "sort harus 'recent' atau 'popular'"}
        ), 400

    start_date = body.get("start_date") or None
    end_date = body.get("end_date") or None

    # 1. Crawl mentah + simpan raw ke disk lokal (perbandingan dosen).
    try:
        raw_df = crawl_posts(
            query=query,
            max_results=max_results,
            videos_per_query=videos_per_query,
            sort=sort,
            start_date=start_date,
            end_date=end_date,
        )
    except ValueError as exc:
        return jsonify({"status": "error", "message": str(exc)}), 400
    raw_path = save_raw_posts(raw_df, query)

    # 2. Pipeline preprocessing.
    spark = _spark_session()
    pre = run_pipeline(spark, raw_df)
    pre.cache()
    rows = pre.collect()
    n_posts = mongo.save_preprocessed(pre, query)

    # 3. TF-IDF + persist (tfidf_docs + vocabulary).
    tfidf_df = compute_tfidf(pre, "tokens_stemmed")
    tfidf_df.cache()
    mongo.save_tfidf(tfidf_df, query)

    # 4. Analisis TF-IDF + persist (collection `analysis`).
    vocabulary = list(tfidf_df.first().vocabulary)
    top_terms = extract_top_n(tfidf_df, vocabulary, n=20)
    bow_comparison = compare_bow_tfidf(tfidf_df, vocabulary)[:ANALYSIS_BOW_TOP_N]
    similarity = compute_similarity(tfidf_df)[:ANALYSIS_SIMILARITY_TOP_K]
    mongo.save_analysis(
        query,
        top_terms=top_terms,
        bow_comparison=bow_comparison,
        similarity=similarity,
    )
    tfidf_df.unpersist()
    wordcloud_data = [{"text": t["term"], "value": t["score"]} for t in top_terms]

    # 5. Word2Vec: latih in-memory per request, cari kata mirip untuk top term.
    sentences = [list(r.tokens_stemmed or []) for r in rows]
    similar_words = []
    if any(sentences):
        w2v_model = train_word2vec(sentences, save_path=None)
        for term in top_terms[:WORD2VEC_SEED_TERMS]:
            neighbours = get_similar_words(w2v_model, term["term"], topn=WORD2VEC_TOPN)
            if neighbours:
                similar_words.append(
                    {
                        "query": term["term"],
                        "similar": [[word, round(score, 6)] for word, score in neighbours],
                    }
                )

    first_page = [r.asDict(recursive=True) for r in rows[:STAGES_PAGE_SIZE]]
    stages = _stages_from_docs(first_page)
    pre.unpersist()

    return jsonify(
        {
            "status": "success",
            "query": query,
            "total_post": n_posts,
            "page": 1,
            "page_size": STAGES_PAGE_SIZE,
            "stages": stages,
            "tfidf": {
                "top_terms": top_terms,
                "bow_comparison": bow_comparison,
                "wordcloud_data": wordcloud_data,
                "similarity": similarity,
            },
            "word2vec": {"similar_words": similar_words},
            "persisted": {
                "raw_file": str(raw_path),
                "mongo_collections": [
                    "posts",
                    "tfidf_docs",
                    "vocabulary",
                    "analysis",
                ],
            },
        }
    )


@api.get("/api/posts")
def posts():
    query = (request.args.get("query") or "").strip()
    if not query:
        return jsonify({"status": "error", "message": "param 'query' wajib"}), 400

    try:
        page = max(1, int(request.args.get("page", 1)))
        page_size = min(
            max(1, int(request.args.get("page_size", STAGES_PAGE_SIZE))),
            STAGES_PAGE_MAX,
        )
    except (TypeError, ValueError):
        return jsonify(
            {"status": "error", "message": "page & page_size harus integer"}
        ), 400

    result = mongo.get_posts(query, page=page, page_size=page_size)
    docs = result.pop("posts")
    result.update(
        {
            "status": "success",
            "query": query,
            "stages": _stages_from_docs(docs),
        }
    )
    return jsonify(result)


def create_app() -> Flask:
    app = Flask(__name__)
    app.register_blueprint(api)
    return app
