# DESIGN.md
# Arsitektur Sistem & Kontrak Interface

> Baca file ini sebelum menulis kode apapun.
> Semua nama folder, nama file, nama fungsi, dan schema kolom di sini adalah kontrak
> antara Satria dan Karin. Jangan ubah tanpa diskusi bersama.

---

## Alur Sistem (End-to-End)

```
[User input topik di Flask UI]
         |
         v
[Crawling modul]  →  raw_post DataFrame
         |
         v
[Text Cleaning]   →  cleaned_text column
         |
         v
[Tokenisasi]      →  tokens_nltk, tokens_spacy, tokens_lemma columns (perbandingan)
         |
         v
[Normalisasi & Stemming]  →  tokens_normalized, tokens_stemmed columns
   Catatan: tokens_lemma = lemmatisasi SpaCy (id_core_news_sm) sebagai pembanding
   untuk tokens_stemmed (Sastrawi rule-based stemmer).
         |
         v
[PySpark Pipeline wraps semua tahap di atas]
         |
         v
    ┌────┴────┐
    │         │
[TF-IDF]  [Word2Vec]
    │         │
    └────┬────┘
         v
[Flask API mengembalikan JSON ke frontend]
         |
         v
[Flask UI: before/after toggle, word cloud, chart perbandingan]
```

---

## Struktur Folder

```
project-root/
│
├── app/
│   ├── __init__.py
│   ├── routes.py              ← Satria: semua Flask API endpoint
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── crawling.py        ← Satria
│   │   ├── cleaning.py        ← Satria
│   │   ├── tokenizer.py       ← Karin
│   │   ├── normalizer.py      ← Karin
│   │   ├── stemmer.py         ← Karin
│   │   └── spark_pipeline.py  ← Satria (wraps semua modul di atas)
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   ├── vocabulary.py      ← Satria (vocab builder)
│   │   ├── tfidf.py           ← Satria (TF, IDF, matrix builder)
│   │   ├── tfidf_analysis.py  ← Karin  (top-N, BoW comparison, similarity)
│   │   └── word2vec.py        ← Karin
│   │
│   ├── static/
│   │   ├── css/
│   │   │   └── style.css      ← Karin
│   │   └── js/
│   │       └── main.js        ← Karin
│   │
│   └── templates/
│       ├── index.html         ← Karin
│       └── result.html        ← Karin
│
├── data/
│   ├── raw/                   ← hasil crawling (gitignored)
│   ├── sample/
│   │   └── sample_posts.csv   ← data contoh untuk testing
│   └── lexicon/               ← kamus referensi NLP (committed ke repo)
│       ├── stopwords-id.txt   ← daftar stopword Bahasa Indonesia
│       └── slang_dict.json    ← kamus normalisasi slang (dibuat di Commit 5)
│
├── notebooks/
│   └── exploration.ipynb      ← eksplorasi awal, boleh berantakan
│
├── tests/
│   ├── test_cleaning.py       ← Satria
│   ├── test_tokenizer.py      ← Karin
│   └── test_tfidf.py          ← Satria + Karin
│
├── requirements.txt
├── run.py                     ← entry point Flask
├── REQUIREMENTS.md
├── DESIGN.md
└── TASKS.md
```

---

## Schema DataFrame (Kontrak Interface A ↔ B)

### Ini adalah perjanjian paling kritis. Jangan ubah nama kolom tanpa kesepakatan.

### 1. Raw DataFrame (output crawling.py)
```
Kolom       : id_str, text, created_at, username
Tipe        : str,    str,  datetime,   str
Contoh      : "1234", "Halo dunia!", 2026-05-20, "user123"
```

### 2. Preprocessed DataFrame (output spark_pipeline.py)
```
Kolom           : id_str, text, cleaned_text, lang, tokens_nltk, tokens_spacy, tokens_lemma, tokens_stemmed, tokens_bigram
Tipe            : str,    str,  str,          str,  list[str],   list[str],    list[str],    list[str],      list[str]

lang            : id|en|unknown via fasttext lid.176.ftz (threshold EN 0.6, short→unknown)
tokens_stemmed  : routed per lang. id→Sastrawi, en→PorterStemmer, unknown→skip
tokens_bigram   : NGram(n=2) atas tokens_stemmed. Tiap elemen = "kata1 kata2" string
```

### 3. TF-IDF DataFrame (output tfidf.py → input tfidf_analysis.py)
```
Kolom           : id_str, tokens_stemmed, tf_vector, idf_vector, tfidf_vector, vocabulary
Tipe            : str,    list[str],      SparseVector, array[float], SparseVector, list[str]

Catatan Satria  : simpan juga vocabulary sebagai list[str] terurut sesuai index
Catatan Karin   : gunakan vocabulary untuk memetakan index ke kata saat Top-N extraction
```

### 4. Word2Vec Output (output word2vec.py)
```
Format          : dict dengan dua kunci:
  "model_path"  : str path ke file model (.bin atau .model)
  "vectors"     : dict[str, list[float]]  — kata → vektor 100 dimensi
  "similar"     : dict[str, list[tuple]] — kata → [(kata_mirip, score), ...]
```

### 5. API Response Format (output routes.py → input main.js)
```json
{
  "status": "success",
  "query": "string topik yang dicrawl",
  "total_post": 100,
  "stages": {
    "raw":       [{"id": "...", "text": "teks mentah"}, ...],
    "cleaned":   [{"id": "...", "text": "teks bersih"}, ...],
    "tokens_nltk":  [{"id": "...", "tokens": ["kata1", ...]}, ...],
    "tokens_spacy": [{"id": "...", "tokens": ["kata1", ...]}, ...],
    "tokens_lemma": [{"id": "...", "tokens": ["kata1", ...]}, ...],
    "stemmed":   [{"id": "...", "tokens": ["kata1", ...]}, ...]
  },
  "tfidf": {
    "top_terms": [{"term": "string", "score": 0.87}, ...],
    "bow_comparison": [{"term": "string", "tfidf": 0.87, "bow": 5}, ...],
    "wordcloud_data": [{"text": "string", "value": 0.87}, ...]
  },
  "word2vec": {
    "similar_words": [{"query": "string", "similar": [["kata", 0.92], ...]}, ...]
  }
}
```

---

## Persistensi MongoDB (requirement dosen: hasil harus bisa dilihat di DB)

Modul `app/db/mongo.py`. Config via `.env`: `MONGO_URI`, `MONGO_DB`.
Tipe Spark (`SparseVector`, `DataFrame`) **tidak** BSON-serializable — dikonversi
dulu ke dict/list Python. `vocabulary` disimpan **sekali per query**, bukan
diulang tiap baris.

Collection (semua di-grup per `query`, idempotent re-run via `delete_many`/upsert):

| Collection   | Isi                                            | Granular   | Sumber                       |
|--------------|------------------------------------------------|------------|------------------------------|
| `posts`      | id_str, text, cleaned_text, tokens_*           | per post   | `save_preprocessed(df, q)`   |
| `tfidf_docs` | id_str, tokens_stemmed, tf/tfidf sparse dict   | per post   | `save_tfidf(tfidf_df, q)`    |
| `vocabulary` | list vocab terurut                             | per query  | `save_tfidf(...)`            |
| `analysis`   | top_terms, bow_comparison, similarity          | per query  | `save_analysis(q, ...)`      |

`SparseVector` → `{term: score}` (sparse, buang nol). Limit dokumen Mongo 16MB:
simpan per-post sparse, jangan jejalkan semua post jadi satu dokumen.

---

## Fungsi Wajib per Modul

### cleaning.py (Satria)
```python
def clean_post(text: str) -> str:
    # Hapus URL, mention (@user), hashtag, emoji
    # Normalisasi whitespace
    # Lowercase
    # Hapus karakter berulang: "bangettttt" → "banget"
    # Return: string bersih

def normalize_slang(text: str, slang_dict: dict) -> str:
    # Ganti kata slang/singkatan dengan bentuk baku
    # Return: string ternormalisasi
```

### tokenizer.py (Karin)
```python
def tokenize_nltk(text: str) -> list[str]:
    # Tokenisasi menggunakan NLTK word_tokenize
    # Hapus stopword bahasa Indonesia
    # Return: list token

def tokenize_spacy(text: str) -> list[str]:
    # Tokenisasi menggunakan SpaCy id_core_news_sm
    # Hapus stopword bahasa Indonesia
    # Return: list token

def compare_tokenizers(text: str) -> dict:
    # Jalankan kedua tokenizer
    # Return: {"nltk": [...], "spacy": [...], "diff": [...]}
```

### stemmer.py (Karin)
```python
def stem_tokens(tokens: list[str]) -> list[str]:
    # Stemming menggunakan PySastrawi
    # Return: list token bentuk dasar
```

### spark_pipeline.py (Satria)
```python
def build_pipeline(spark: SparkSession) -> Pipeline:
    # Bungkus cleaning, tokenisasi, stemming sebagai Spark UDF
    # Return: fitted Spark ML Pipeline

def run_pipeline(spark: SparkSession, df: DataFrame) -> DataFrame:
    # Jalankan pipeline di atas raw DataFrame
    # Return: preprocessed DataFrame sesuai schema bagian 2
```

### tfidf.py (Satria)
```python
def build_vocabulary(df: DataFrame, token_col: str) -> list[str]:
    # Return: vocabulary list terurut

def compute_tfidf(df: DataFrame, token_col: str) -> DataFrame:
    # Gunakan Spark MLlib CountVectorizer + IDF
    # Return: DataFrame sesuai schema bagian 3
```

### tfidf_analysis.py (Karin)
```python
def extract_top_n(tfidf_df: DataFrame, vocabulary: list[str], n: int = 20) -> list[dict]:
    # Return: [{"term": ..., "score": ...}, ...]

def compare_bow_tfidf(tfidf_df: DataFrame, vocabulary: list[str]) -> list[dict]:
    # Return: [{"term": ..., "tfidf": ..., "bow": ...}, ...]

def compute_similarity(tfidf_df: DataFrame) -> list[dict]:
    # Cosine similarity antar post
    # Return: [{"post_a": id, "post_b": id, "score": float}, ...]
```

### word2vec.py (Karin)
```python
def train_word2vec(sentences: list[list[str]], vector_size: int = 100) -> Word2Vec:
    # Latih model menggunakan Gensim
    # Return: trained Word2Vec model

def get_similar_words(model: Word2Vec, word: str, topn: int = 10) -> list[tuple]:
    # Return: [(kata, score), ...]
```

---

## Catatan Penting

- Semua UDF PySpark harus di-register di `spark_pipeline.py`, bukan tersebar di masing-masing modul NLP.
- File model Word2Vec disimpan di `data/models/` (gitignored karena besar).
- Data crawl mentah disimpan di `data/raw/` (gitignored). Sertakan minimal `data/sample/sample_posts.csv` untuk testing offline.
- File referensi NLP (`stopwords-id.txt`, `slang_dict.json`, dst.) ditaruh di `data/lexicon/` dan **di-commit** ke repo (bukan gitignored). Path absolut sebaiknya diturunkan dari `Path(__file__).resolve().parents[N] / "data" / "lexicon" / ...` di modul masing-masing.
- `requirements.txt` diupdate setiap kali ada library baru yang ditambahkan. Jangan add library tanpa update ini.

### Crawling — YouTube Comments

Twitter API berbayar, Apify free-tier demo-only, Reddit script app sulit
didapat. Live crawling **dialihkan ke komentar YouTube** lewat dua library:

- [`youtube-comment-downloader`](https://github.com/egbertbouman/youtube-comment-downloader)
  — scrape komentar lewat endpoint `youtubei.googleapis.com` tanpa auth/API key.
- [`yt-dlp`](https://github.com/yt-dlp/yt-dlp) — keyword search (`ytsearchN:<query>`)
  untuk dapat list video ID dari kata kunci.

**Tanpa setup kredensial.** Tinggal install paket, langsung jalan.

**Signature**: `crawl_posts(query, max_results, *, videos_per_query=5,
sort="recent", start_date=None, end_date=None)`.

`query` diinterpretasikan:
- 11 karakter alfanumerik + `_-` → video ID langsung.
- URL `youtube.com/watch?v=...`, `youtu.be/...`, `/shorts/...`, `/embed/...` → diambil video ID.
- Lainnya → keyword search via yt-dlp, ambil top `videos_per_query` video.

Mapping field komentar → schema Raw:

| Komentar field             | → schema      |
|----------------------------|---------------|
| `cid`                      | `id_str`      |
| `text`                     | `text`        |
| `time_parsed` (epoch)      | `created_at`  |
| `author`                   | `username`    |

`sort`: `"recent"` (sort by recent, mapping ke flag 1) atau `"popular"` (flag 0).

Filter tanggal (`start_date`/`end_date`, format `YYYY-MM-DD`) diterapkan
client-side setelah komentar dipanen. Komentar dengan `time_parsed` `None`
lolos filter (tidak dibuang) supaya tidak hilang massive.

Bila scraping gagal (rate-limit, layout berubah, no internet, dll.),
`crawl_posts` fallback ke `data/sample/sample_posts.csv` supaya pipeline
tetap bisa dites offline.
