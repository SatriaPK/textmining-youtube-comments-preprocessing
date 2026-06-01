# Flask API endpoint.
# Alur POST /api/process: crawl -> simpan raw lokal -> pipeline -> tfidf,
# persist hasil ke MongoDB di tiap tahap.

from __future__ import annotations

import logging
from typing import Optional

from flask import Blueprint, Flask, jsonify, render_template, request, send_file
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
import io
import re
import pandas as pd

logger = logging.getLogger(__name__)

ANALYSIS_BOW_TOP_N = 50
ANALYSIS_SIMILARITY_TOP_K = 200
SIMILARITY_MAX_DOCS = 2000
WORD2VEC_SEED_TERMS = 10
WORD2VEC_TOPN = 10
WORD2VEC_MAX_DOCS = 2000
MAX_RESULTS_CAP = 10000
STAGES_PAGE_SIZE = 100
STAGES_PAGE_MAX = 500

api = Blueprint("api", __name__)

_spark: Optional[SparkSession] = None


def _spark_session() -> SparkSession:
    global _spark
    if _spark is None:
        _spark = get_or_create_spark()
    return _spark


def _analyze_bigram(pre, query: str) -> dict:
    """Run TF-IDF analysis untuk tokens_bigram, simpan ke Mongo, return ringkasan."""
    # Project hanya kolom yang dibutuhkan supaya compute_tfidf bebas rename
    # tokens_bigram -> tokens_stemmed tanpa collision dengan kolom existing.
    bi_input = pre.select("id_str", "tokens_bigram")
    tfidf_bi_df, vocab_bi, _ = compute_tfidf(bi_input, "tokens_bigram")
    tfidf_bi_df.cache()
    try:
        mongo.save_tfidf(
            tfidf_bi_df,
            query,
            vocab_bi,
            collection="tfidf_bigram_docs",
            vocab_collection="vocabulary_bigram",
        )
        top_phrases = extract_top_n(tfidf_bi_df, vocab_bi, n=20)
        bow_bigram = compare_bow_tfidf(tfidf_bi_df, vocab_bi)[:ANALYSIS_BOW_TOP_N]
    finally:
        tfidf_bi_df.unpersist()

    wordcloud_bi = [{"text": t["term"], "value": t["score"]} for t in top_phrases]
    return {
        "top_terms": top_phrases,
        "bow_comparison": bow_bigram,
        "wordcloud_data": wordcloud_bi,
    }


def _stages_from_docs(docs: list[dict]) -> dict:
    return {
        "raw": [{"id": d["id_str"], "text": d.get("text")} for d in docs],
        "cleaned": [{"id": d["id_str"], "text": d.get("cleaned_text")} for d in docs],
        "lang": [{"id": d["id_str"], "lang": d.get("lang") or "id"} for d in docs],
        "tokens_nltk": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_nltk") or [])} for d in docs
        ],
        "tokens_spacy": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_spacy") or [])} for d in docs
        ],
        "tokens_lemma": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_lemma") or [])} for d in docs
        ],
        "stemmed": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_stemmed") or [])} for d in docs
        ],
        "tokens_bigram": [
            {"id": d["id_str"], "tokens": list(d.get("tokens_bigram") or [])} for d in docs
        ],
    }


@api.get("/")
def index():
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
    spark = _spark_session()
    pre = run_pipeline(spark, raw_df)
    pre.cache()

    try:
        n_posts = mongo.save_preprocessed(pre, query)

        tfidf_df, vocabulary, idf_values = compute_tfidf(pre, "tokens_stemmed")
        tfidf_df.cache()

        bigram_analysis = _analyze_bigram(pre, query)

        w2v_rows = pre.select("tokens_stemmed").limit(WORD2VEC_MAX_DOCS).toLocalIterator()
        sentences = [list(r.tokens_stemmed or []) for r in w2v_rows]

        first_page = [r.asDict(recursive=True) for r in pre.take(STAGES_PAGE_SIZE)]

    finally:
        pre.unpersist()

    stages = _stages_from_docs(first_page)

    try:
        mongo.save_tfidf(tfidf_df, query, vocabulary)

        top_terms = extract_top_n(tfidf_df, vocabulary, n=20)
        bow_comparison = compare_bow_tfidf(tfidf_df, vocabulary)[:ANALYSIS_BOW_TOP_N]

        if n_posts <= SIMILARITY_MAX_DOCS:
            similarity = compute_similarity(tfidf_df)[:ANALYSIS_SIMILARITY_TOP_K]
        else:
            similarity = []
            logger.info(
                "skip compute_similarity: n_posts=%d > %d",
                n_posts, SIMILARITY_MAX_DOCS,
            )

        mongo.save_analysis(
            query,
            top_terms=top_terms,
            bow_comparison=bow_comparison,
            similarity=similarity,
        )
    finally:
        tfidf_df.unpersist()

    wordcloud_data = [{"text": t["term"], "value": t["score"]} for t in top_terms]

    similar_words = []
    if any(sentences):
        w2v_model = train_word2vec(sentences, save_path=None)
        for term in top_terms[:WORD2VEC_SEED_TERMS]:
            neighbours = get_similar_words(w2v_model, term["term"], topn=WORD2VEC_TOPN)
            if neighbours:
                similar_words.append({
                    "query": term["term"],
                    "similar": [[word, round(score, 6)] for word, score in neighbours],
                })
    del sentences

    return jsonify({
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
        "tfidf_bigram": bigram_analysis,
        "word2vec": {"similar_words": similar_words},
        "persisted": {
            "raw_file": str(raw_path),
            "mongo_collections": [
                "posts", "tfidf_docs", "vocabulary",
                "tfidf_bigram_docs", "vocabulary_bigram", "analysis",
            ],
        },
    })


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


DOWNLOAD_MAX_ROWS = 50_000
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _safe_filename(query: str, ext: str) -> str:
    base = _SAFE_NAME_RE.sub("_", query).strip("_") or "corpus"
    return f"{base}_preprocessed.{ext}"


@api.get("/api/download")
def download_corpus():
    query = (request.args.get("query") or "").strip()
    fmt = (request.args.get("format") or "csv").lower()
    if not query:
        return jsonify({"status": "error", "message": "param 'query' wajib"}), 400
    if fmt not in {"csv", "json", "parquet"}:
        return jsonify(
            {"status": "error", "message": "format harus csv | json | parquet"}
        ), 400

    result = mongo.get_posts(query, page=1, page_size=DOWNLOAD_MAX_ROWS)
    docs = result.get("posts") or []
    if not docs:
        return jsonify(
            {"status": "error", "message": f"tidak ada data untuk query '{query}'"}
        ), 404

    df = pd.DataFrame(docs)
    for col in ("tokens_nltk", "tokens_spacy", "tokens_lemma", "tokens_stemmed"):
        if col in df.columns:
            df[col] = df[col].apply(lambda v: list(v) if v is not None else [])

    buf = io.BytesIO()
    if fmt == "parquet":
        df.to_parquet(buf, index=False, engine="pyarrow", compression="snappy")
        mime, ext = "application/octet-stream", "parquet"
    elif fmt == "json":
        for col in ("tokens_nltk", "tokens_spacy", "tokens_lemma", "tokens_stemmed"):
            if col in df.columns:
                df[col] = df[col].apply(list)
        buf.write(df.to_json(orient="records", force_ascii=False).encode("utf-8"))
        mime, ext = "application/json", "json"
    else:
        export = df.copy()
        for col in ("tokens_nltk", "tokens_spacy", "tokens_lemma", "tokens_stemmed"):
            if col in export.columns:
                export[col] = export[col].apply(lambda toks: " ".join(toks))
        export.to_csv(buf, index=False)
        mime, ext = "text/csv; charset=utf-8", "csv"

    buf.seek(0)
    return send_file(
        buf,
        mimetype=mime,
        as_attachment=True,
        download_name=_safe_filename(query, ext),
    )


@api.post("/api/upload")
def upload_csv():
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "file CSV tidak ditemukan"}), 400

    file = request.files["file"]
    if not file.filename.endswith(".csv"):
        return jsonify({"status": "error", "message": "hanya file .csv yang diterima"}), 400

    query = (request.form.get("query") or "").strip()
    if not query:
        return jsonify({"status": "error", "message": "field 'query' wajib"}), 400

    try:
        raw_df = pd.read_csv(io.BytesIO(file.read()), dtype=str, keep_default_na=False)
    except Exception as exc:
        return jsonify({"status": "error", "message": f"gagal membaca CSV: {exc}"}), 400

    # normalisasi kolom supaya kompatibel dengan pipeline
    if "full_text" in raw_df.columns and "text" not in raw_df.columns:
        raw_df = raw_df.rename(columns={"full_text": "text"})

    missing = [c for c in ["id_str", "text"] if c not in raw_df.columns]
    if missing:
        return jsonify({
            "status": "error",
            "message": f"kolom wajib tidak ada: {', '.join(missing)}"
        }), 400

    if "username" not in raw_df.columns:
        raw_df["username"] = ""
    if "created_at" not in raw_df.columns:
        raw_df["created_at"] = ""

    raw_df = raw_df[["id_str", "text", "created_at", "username"]].head(MAX_RESULTS_CAP)

    # lanjutkan pipeline yang sama persis dengan /api/process
    raw_path = save_raw_posts(raw_df, query)
    spark = _spark_session()
    pre = run_pipeline(spark, raw_df)
    pre.cache()

    try:
        n_posts = mongo.save_preprocessed(pre, query)
        tfidf_df, vocabulary, idf_values = compute_tfidf(pre, "tokens_stemmed")
        tfidf_df.cache()

        bigram_analysis = _analyze_bigram(pre, query)

        w2v_rows = pre.select("tokens_stemmed").limit(WORD2VEC_MAX_DOCS).toLocalIterator()
        sentences = [list(r.tokens_stemmed or []) for r in w2v_rows]
        first_page = [r.asDict(recursive=True) for r in pre.take(STAGES_PAGE_SIZE)]
    finally:
        pre.unpersist()

    stages = _stages_from_docs(first_page)

    try:
        mongo.save_tfidf(tfidf_df, query, vocabulary)
        top_terms = extract_top_n(tfidf_df, vocabulary, n=20)
        bow_comparison = compare_bow_tfidf(tfidf_df, vocabulary)[:ANALYSIS_BOW_TOP_N]
        if n_posts <= SIMILARITY_MAX_DOCS:
            similarity = compute_similarity(tfidf_df)[:ANALYSIS_SIMILARITY_TOP_K]
        else:
            similarity = []
        mongo.save_analysis(query, top_terms=top_terms, bow_comparison=bow_comparison, similarity=similarity)
    finally:
        tfidf_df.unpersist()

    wordcloud_data = [{"text": t["term"], "value": t["score"]} for t in top_terms]
    similar_words = []
    if any(sentences):
        w2v_model = train_word2vec(sentences, save_path=None)
        for term in top_terms[:WORD2VEC_SEED_TERMS]:
            neighbours = get_similar_words(w2v_model, term["term"], topn=WORD2VEC_TOPN)
            if neighbours:
                similar_words.append({
                    "query": term["term"],
                    "similar": [[word, round(score, 6)] for word, score in neighbours],
                })
    del sentences

    return jsonify({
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
        "tfidf_bigram": bigram_analysis,
        "word2vec": {"similar_words": similar_words},
        "persisted": {
            "raw_file": str(raw_path),
            "mongo_collections": [
                "posts", "tfidf_docs", "vocabulary",
                "tfidf_bigram_docs", "vocabulary_bigram", "analysis",
            ],
        },
    })


def create_app() -> Flask:
    app = Flask(__name__)
    app.register_blueprint(api)
    return app
