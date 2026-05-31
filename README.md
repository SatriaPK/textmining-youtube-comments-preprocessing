# Text Mining & Preprocessing — YouTube Comments

Proyek kelompok mata kuliah Big Data.
Pipeline preprocessing teks komentar YouTube berbahasa Indonesia:
crawling → cleaning → tokenizing (NLTK + SpaCy) → stemming (Sastrawi) →
TF-IDF + BoW comparison + cosine similarity → Word2Vec.
Persistensi ke MongoDB, served via Flask + UI tunggal.

## Anggota

- Satria | Backend, Data Pipeline, PySpark, MongoDB, Routes
- Karin  | NLP (tokenizer, stemmer, Word2Vec), TF-IDF analysis, Frontend

## Stack

- Python 3.12, Flask
- PySpark 3.4+ (driver-only `local[*]`)
- NLTK, SpaCy (`id_core_news_sm`), Sastrawi
- gensim (Word2Vec)
- pandas, scikit-learn
- youtube-comment-downloader, yt-dlp
- MongoDB 6+ (`pymongo`)

## Prasyarat

1. Python 3.12
2. MongoDB 6+ aktif di `localhost:27017` (override via `.env`)
3. Java 11+ (untuk PySpark)
4. Disk minimal 2 GB free (Spark scratch + raw cache)

## Setup

```bash
git clone <repo>
cd text-mining-preprocessing

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install pyarrow                # (opsional) accelerate Spark <-> pandas
python -m spacy download id_core_news_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('punkt_tab')"
```

Buat `.env` di root:

```env
MONGO_URI=mongodb://localhost:27017
MONGO_DB=text_mining
```

Start MongoDB:

```bash
sudo systemctl start mongod
mongosh --eval 'db.runCommand({ping:1})'   # cek konektivitas
```

## Jalankan

```bash
python run.py
# Flask listen di http://127.0.0.1:5000
```

Buka browser ke `http://127.0.0.1:5000/` dan isi form, atau pakai curl:

```bash
curl -sS -X POST http://127.0.0.1:5000/api/process \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "timnas indonesia",
    "max_results": 1000,
    "videos_per_query": 5,
    "sort": "recent"
  }' | jq '.status, .total_post, .tfidf.top_terms[:5]'
```

Parameter `max_results` di-cap 10000 (sesuai requirement dosen).

## Endpoint

| Method | Path | Fungsi |
|--------|------|--------|
| GET    | `/`              | Single-page UI |
| GET    | `/api/health`    | Liveness check |
| POST   | `/api/process`   | Crawl + pipeline + TF-IDF + W2V + persist |
| GET    | `/api/posts`     | Paginasi hasil preprocessed dari Mongo |

### `POST /api/process` body

```json
{
  "query": "timnas indonesia",
  "max_results": 1000,
  "videos_per_query": 5,
  "sort": "recent",
  "start_date": "2026-01-01",
  "end_date": "2026-05-31"
}
```

`start_date`/`end_date` opsional. `sort` ∈ `"recent" | "popular"`.

### `GET /api/posts?query=...&page=1&page_size=100`

Halaman selanjutnya dari `stages` (dibaca dari Mongo, bukan re-process).

## Output MongoDB

Database `text_mining` (default), grup per `query`:

| Collection   | Granular | Isi |
|--------------|----------|-----|
| `posts`      | per post | `id_str, text, cleaned_text, tokens_nltk, tokens_spacy, tokens_stemmed` |
| `tfidf_docs` | per post | `id_str, tokens_stemmed, tf/tfidf` (sparse dict) |
| `vocabulary` | per query | list vocab terurut |
| `analysis`   | per query | `top_terms, bow_comparison, similarity` |

Cek isi:

```bash
mongosh text_mining --eval 'db.posts.countDocuments({})'
mongosh text_mining --eval 'db.analysis.find({}, {top_terms:1}).limit(1)'
```

## Skala 10k komentar

Diuji sampai `max_results=10000`. Catatan tuning:

- Spark driver heap dinaikkan ke `4g` (lihat `app/pipeline/spark_pipeline.py`)
- `compute_similarity` di-skip otomatis bila `n_posts > 2000` (O(n²) — gunakan Spark LSH untuk skala penuh)
- Word2Vec corpus di-cap ke 2000 dokumen (gensim train in-driver)

## Smoke test

Pipeline preprocessing saja (tanpa Flask, tanpa Mongo):

```bash
python -m app.pipeline.spark_pipeline "timnas indonesia" 10000
```

## Struktur

```
app/
  routes.py              # Flask endpoints
  pipeline/
    crawling.py          # YouTube + fallback sample CSV
    cleaning.py
    normalizer.py
    tokenizer.py         # NLTK + SpaCy
    stemmer.py           # Sastrawi
    spark_pipeline.py    # PySpark wrap
  features/
    vocabulary.py
    tfidf.py
    tfidf_analysis.py    # top-N, BoW comparison, similarity
    word2vec.py
  db/mongo.py
  static/ templates/
data/
  raw/         # gitignored, hasil crawl
  sample/      # data contoh untuk fallback
  lexicon/     # stopwords-id.json, slang_dict.json
tests/
.documentation/         # REQUIREMENTS, DESIGN, TASKS
```

## Troubleshooting

| Gejala | Penyebab | Fix |
|--------|----------|-----|
| `ConnectionRefusedError ... 27017` | mongod mati | `sudo systemctl start mongod` |
| `OSError: ... id_core_news_sm` | model SpaCy belum di-download | `python -m spacy download id_core_news_sm` |
| `LookupError: punkt` | NLTK data belum di-download | jalankan blok `nltk.download(...)` di Setup |
| `java.lang.OutOfMemoryError` | heap < 4g atau corpus > 10k | naikkan `spark.driver.memory` di `spark_pipeline.py` |
| `PACKAGE_NOT_INSTALLED: PyArrow` (warning) | pyarrow tidak di-install | `pip install pyarrow` (opsional, fallback otomatis) |
| `RuntimeError: Tidak ada video YouTube` | rate-limit / IP diblokir | tunggu beberapa menit atau ganti query |
| Crawl gagal total | YouTube down / koneksi mati | fallback otomatis ke `data/sample/sample_posts.csv` |

## Tests

```bash
pytest tests/                   # unit tests
python test_run.py              # CLI smoke
python -m app.pipeline.spark_pipeline "<query>" <n>   # pipeline smoke
```

## Dokumentasi internal

- `.documentation/REQUIREMENTS.md` — requirement dari dosen
- `.documentation/DESIGN.md` — kontrak interface antar modul (frozen)
- `.documentation/TASKS.md` — pembagian commit
