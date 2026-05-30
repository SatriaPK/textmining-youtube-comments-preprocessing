# Persistensi hasil pipeline & TF-IDF ke MongoDB.
# Tipe Spark (SparseVector, DataFrame) tidak BSON-serializable, jadi semua
# dikonversi ke dict/list Python dulu sebelum insert.
#
# Collection (di-grup per `query` supaya bisa dilihat & di-refresh ulang):
#   posts      : preprocessed text + tokens, per post
#   tfidf_docs : TF & TF-IDF sparse {term: score}, per post
#   vocabulary : list vocab terurut, satu dokumen per query
#   analysis   : output tfidf_analysis (top-N, bow, similarity), satu per query

from __future__ import annotations

import os
from typing import Optional

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.database import Database
from pyspark.ml.linalg import SparseVector
from pyspark.sql import DataFrame

load_dotenv()

_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        uri = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
        _client = MongoClient(uri)
    return _client


def get_db(name: Optional[str] = None) -> Database:
    db_name = name or os.environ.get("MONGO_DB", "text_mining")
    return get_client()[db_name]


def ensure_indexes(db: Optional[Database] = None) -> None:
    db = db or get_db()
    db["posts"].create_index("query")
    db["tfidf_docs"].create_index("query")


def _vec_to_dict(vec: Optional[SparseVector], vocab: list[str]) -> dict[str, float]:
    # SparseVector -> {term: score}, buang nol (sudah sparse by nature).
    if vec is None:
        return {}
    return {vocab[int(i)]: float(v) for i, v in zip(vec.indices, vec.values)}


def save_preprocessed(df: DataFrame, query: str, *, collection: str = "posts") -> int:
    # df sesuai schema Preprocessed (id_str, text, cleaned_text, tokens_*).
    col = get_db()[collection]
    docs = []
    for row in df.collect():
        doc = row.asDict(recursive=True)
        doc["query"] = query
        docs.append(doc)
    col.delete_many({"query": query})
    if docs:
        col.insert_many(docs)
    return len(docs)


def save_tfidf(
    tfidf_df: DataFrame,
    query: str,
    *,
    collection: str = "tfidf_docs",
    vocab_collection: str = "vocabulary",
) -> int:
    # tfidf_df sesuai schema TF-IDF (output compute_tfidf).
    # Vocabulary disimpan SEKALI per query (bukan diulang tiap baris).
    rows = tfidf_df.collect()
    if not rows:
        return 0

    db = get_db()
    vocab = list(rows[0].vocabulary)
    db[vocab_collection].replace_one(
        {"_id": query},
        {"_id": query, "vocabulary": vocab},
        upsert=True,
    )

    docs = []
    for row in rows:
        docs.append(
            {
                "query": query,
                "id_str": row.id_str,
                "tokens_stemmed": list(row.tokens_stemmed) if row.tokens_stemmed else [],
                "tf": _vec_to_dict(row.tf_vector, vocab),
                "tfidf": _vec_to_dict(row.tfidf_vector, vocab),
            }
        )

    col = db[collection]
    col.delete_many({"query": query})
    col.insert_many(docs)
    return len(docs)


def save_analysis(
    query: str,
    *,
    top_terms: list[dict],
    bow_comparison: list[dict],
    similarity: list[dict],
    collection: str = "analysis",
) -> None:
    # Output tfidf_analysis.py (sudah list[dict], langsung BSON-ready).
    get_db()[collection].replace_one(
        {"_id": query},
        {
            "_id": query,
            "top_terms": top_terms,
            "bow_comparison": bow_comparison,
            "similarity": similarity,
        },
        upsert=True,
    )


def get_posts(
    query: str,
    *,
    page: int = 1,
    page_size: int = 100,
    collection: str = "posts",
) -> dict:
    # Ambil preprocessed posts per query secara paginated (response /process
    # cuma kirim halaman pertama; sisanya diambil lewat endpoint ini).
    col = get_db()[collection]
    total = col.count_documents({"query": query})
    cursor = (
        col.find({"query": query}, {"_id": 0, "query": 0})
        .sort("id_str", 1)
        .skip((page - 1) * page_size)
        .limit(page_size)
    )
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "posts": list(cursor),
    }
