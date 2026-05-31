# TASKS.md
# Rencana Commit & Pembagian Tugas

> File ini adalah panduan urutan pengerjaan dan commit ke GitHub.
> Setiap kali mulai kerja, cek task mana yang belum selesai di sini.
> Update status [ ] → [x] setelah selesai dan commit.

---

## Aturan Commit

- Satu commit = satu unit kerja yang berdiri sendiri dan bisa dijalankan
- Format pesan commit: `[SIAPA] FASE: deskripsi singkat`
  - Contoh: `[Satria] Setup: init project structure dan requirements.txt`
  - Contoh: `[Karin] NLP: implementasi tokenizer NLTK dan SpaCy`
- Jangan commit file yang belum bisa dijalankan (kecuali stub/skeleton yang jelas)
- Merge ke `main` hanya setelah keduanya sepakat saat integrasi

---

## Branch Strategy

```
main
├── satria/setup          ← Satria: fase 1-2
├── satria/pipeline       ← Satria: fase 3-4
├── karin/nlp             ← Karin: fase 3-4
└── integration           ← Bersama: fase 5
```

---

## FASE 1 — Project Setup (Bersama, hari 1)

Dikerjakan **bersama-sama** sebelum berpisah ke branch masing-masing.

### Commit 1 — `[Bersama] Setup: init repository`
- [x] Buat repo GitHub, invite keduanya sebagai collaborator
- [x] Buat struktur folder sesuai DESIGN.md
- [x] Buat `run.py` (Flask entry point kosong)
- [x] Buat `app/__init__.py`
- [x] Buat `.gitignore` (exclude `data/raw/`, `data/models/`, `__pycache__/`, `.env`, `*.pyc`)
- [x] Commit semua file skeleton

### Commit 2 — `[Bersama] Setup: requirements dan sample data`
- [x] Buat `requirements.txt` lengkap (lihat daftar di bawah)
- [x] Taruh `data/sample/sample_posts.csv` (minimal 50 post contoh)
- [x] Buat `README.md` singkat (nama proyek, cara install, cara run)
- [x] Push ke `main`

```
# requirements.txt
flask>=2.3
pyspark>=3.4
nltk>=3.8
spacy>=3.7.0,<3.8.0
PySastrawi>=1.0
gensim>=4.3
pandas>=2.0
scikit-learn>=1.3
emoji>=2.8
youtube-comment-downloader>=0.1.76
yt-dlp>=2024.5.27
python-dotenv>=1.0
wordcloud>=1.9
```

> Catatan source data: Twitter API berbayar, Apify free-tier demo-only,
> Reddit script app susah didapat. Live crawling dialihkan ke **komentar
> YouTube** via `youtube-comment-downloader` + `yt-dlp` (search) — tanpa
> auth/API key. Sample dataset Twitter (`data/sample/sample_posts.csv`)
> tetap dipakai sebagai fallback offline + dataset pendamping. Schema output
> DataFrame tidak berubah (id_str, text, created_at, username).

---

## FASE 2 — Crawling & Data Layer (Satria)

Branch: `satria/setup`

### Commit 3 — `[Satria] Crawling: modul crawling YouTube comments`
- [x] Buat `app/pipeline/crawling.py`
- [x] Implementasi fungsi `crawl_posts(query, max_results) -> DataFrame`
- [x] Integrasi `youtube-comment-downloader` (scrape komentar tanpa auth)
- [x] Integrasi `yt-dlp` untuk keyword search (`ytsearchN:<query>`)
- [x] Support `query` sebagai keyword, URL video, atau ID video (11 char)
- [x] Output DataFrame sesuai schema Raw (id_str, text, created_at, username)
- [x] Tambah filter tanggal `start_date`/`end_date` (post-filter setelah fetch)
- [x] Tambah mode fallback: jika scraping gagal, load dari `data/sample/`
- [x] Test manual: pastikan output kolom sesuai schema di DESIGN.md

### Commit 4 — `[Satria] Crawling: eksplorasi kualitas data`
- [x] Cek missing values, duplikat, post non-Indonesia
- [x] Tambah fungsi `check_data_quality(df) -> dict` yang return statistik dasar
- [x] Simpan ringkasan kualitas sebagai log ke console saat pipeline dijalankan

---

## FASE 3A — Text Cleaning & PySpark (Satria)

Branch: `satria/pipeline`

### Commit 5 — `[Satria] Cleaning: implementasi text cleaning`
- [x] Buat `app/pipeline/cleaning.py`
- [x] Implementasi `clean_post(text) -> str` sesuai spesifikasi di DESIGN.md
- [x] Implementasi `normalize_slang(text, slang_dict) -> str`
- [x] Buat `data/lexicon/slang_dict.json` berisi minimal 50 kata slang YouTube/Twitter Indonesia
- [x] Buat `tests/test_cleaning.py` dengan minimal 10 test case
- [x] Jalankan test, pastikan semua pass sebelum commit

### Commit 6 — `[Satria] Spark: bungkus pipeline ke PySpark`
- [x] Buat `app/pipeline/spark_pipeline.py`
- [x] Daftarkan `clean_post` dan `normalize_slang` sebagai Spark UDF
- [x] Implementasi `build_pipeline(spark) -> Pipeline`
- [x] Implementasi `run_pipeline(spark, df) -> DataFrame`
- [x] Test dengan `data/sample/sample_preprocessed.csv`
- [x] Pastikan output DataFrame sesuai schema Preprocessed di DESIGN.md

---

## FASE 3B — NLP Pipeline (Karin)

Branch: `karin/nlp`

### Commit 7 — `[Karin] NLP: implementasi tokenizer NLTK dan SpaCy`
- [x] Buat `app/pipeline/tokenizer.py`
- [x] Implementasi `tokenize_nltk(text) -> list[str]`
- [x] Implementasi `tokenize_spacy(text) -> list[str]` (download `id_core_news_sm` jika belum)
- [x] Implementasi `compare_tokenizers(text) -> dict`
- [x] Buat `tests/test_tokenizer.py` dengan minimal 8 test case
- [x] Pastikan output berupa list bersih (tidak ada tanda baca, stopword sudah dihapus)

### Commit 8 — `[Karin] NLP: stemming dengan PySastrawi`
- [x] Buat `app/pipeline/stemmer.py`
- [x] Implementasi `stem_tokens(tokens) -> list[str]`
- [x] Buat `app/pipeline/normalizer.py`
- [x] Implementasi `remove_stopwords(tokens) -> list[str]` dengan daftar stopword Indonesia
- [x] Update `app/pipeline/spark_pipeline.py`: tambah UDF tokenizer dan stemmer
  - **Koordinasi dengan Satria sebelum push ke branch ini**
- [x] Update `tests/test_tokenizer.py` dengan test case stemming

---

## FASE 4A — TF-IDF Komputasi (Satria)

Branch: `satria/pipeline`

### Commit 9 — `[Satria] TF-IDF: vocabulary builder dan TF calculator`
- [x] Buat `app/features/vocabulary.py`
- [x] Implementasi `build_vocabulary(df, token_col) -> list[str]` via Spark CountVectorizer
- [x] Buat `app/features/tfidf.py`
- [x] Implementasi TF dengan mode `raw_count` dan `log_norm`
- [x] Pastikan vocabulary list terurut dan tersimpan bisa diakses Karin

### Commit 10 — `[Satria] TF-IDF: IDF calculator dan matrix builder`
- [x] Implementasi IDF (`smooth` dan `standard` mode) di `tfidf.py`
- [x] Implementasi `compute_tfidf(df, token_col) -> DataFrame`
- [x] Output DataFrame sesuai schema TF-IDF di DESIGN.md (wajib ada kolom `vocabulary`)
- [x] Buat `tests/test_tfidf.py` untuk validasi output shape dan tipe data

---

## FASE 4B — Feature Analysis & Word2Vec (Karin)

Branch: `karin/nlp`

### Commit 11 — `[Karin] TF-IDF: analisis dan perbandingan`
- [x] Buat `app/features/tfidf_analysis.py`
- [x] Implementasi `extract_top_n(tfidf_df, vocabulary, n=20) -> list[dict]`
- [x] Implementasi `compare_bow_tfidf(tfidf_df, vocabulary) -> list[dict]`
- [x] Implementasi `compute_similarity(tfidf_df) -> list[dict]` (cosine similarity)
- [x] **Pastikan Satria sudah selesai Commit 10 sebelum mulai ini**
- [x] Test dengan output dari `tfidf.py` menggunakan sample data

### Commit 12 — `[Karin] Word2Vec: training dan similarity`
- [x] Buat `app/features/word2vec.py`
- [x] Implementasi `train_word2vec(sentences, vector_size=100) -> Word2Vec`
- [x] Implementasi `get_similar_words(model, word, topn=10) -> list[tuple]`
- [x] Simpan model ke `data/models/word2vec.model` (gitignored)
- [x] Tambah fungsi utilitas untuk load model yang sudah ada

---

## FASE 4C — Flask Backend (Satria)

Branch: `satria/pipeline`

### Commit 13 — `[Satria] Flask: API routes`
- [x] Buat `app/routes.py` (Blueprint `api` + `create_app`), wire `run.py`
- [x] Implementasi endpoint `POST /api/process` yang menerima `{"query": "string"}`
- [x] Endpoint menjalankan: crawling → pipeline → tfidf → kembalikan JSON sesuai schema API di DESIGN.md (bagian `tfidf.top_terms` dst. masih kosong, nunggu Commit 11 Karin)
- [x] Implementasi endpoint `GET /api/health` untuk cek status server
- [ ] Test dengan Postman atau curl sebelum commit (sementara sudah dites via Flask test client: health 200, guard query kosong 400)

### Commit 13b — `[Satria] MongoDB: persistensi hasil + raw data`
> Requirement tambahan dosen: hasil harus bisa dilihat di DB, dan raw data
> harus tersimpan sebagai perbandingan (before/after pipeline).
- [x] Buat `app/db/mongo.py` — converter SparseVector→sparse dict, `save_preprocessed`, `save_tfidf`, `save_analysis`, `ensure_indexes`
- [x] Tambah `pymongo` ke `requirements.txt`, `MONGO_URI`/`MONGO_DB` ke `.env`
- [x] Update DESIGN.md (section "Persistensi MongoDB" — schema collection)
- [x] Tulis raw crawl (sebelum pipeline) ke `data/raw/` (disk lokal, gitignored) untuk perbandingan dosen — TIDAK ke Mongo karena raw berat → `save_raw_posts(df, query)` di `crawling.py`
- [x] Wire `save_raw_posts` + `save_preprocessed` + `save_tfidf` ke `routes.py` setelah pipeline & tfidf jalan
- [x] Wire `save_analysis` ke `routes.py` setelah tfidf_analysis (tunggu Commit 11 Karin)
- [x] Verifikasi terisi: end-to-end run → `posts`=30, `tfidf_docs`=30, `vocabulary`=299 (collection `analysis` belum, nunggu Karin)

---

## FASE 4D — Flask UI (Karin)

Branch: `karin/nlp`

### Commit 14 — `[Karin] UI: halaman utama dan form input`
- [ ] Buat `app/templates/index.html`
- [ ] Form input query topik
- [ ] Tampilkan raw post saat data kembali
- [ ] Buat `app/static/css/style.css` dengan tampilan bersih dan responsif

### Commit 15 — `[Karin] UI: before/after toggle dan perbandingan tokenizer`
- [ ] Buat `app/templates/result.html`
- [ ] Toggle per tahap: raw → cleaned → tokenized → stemmed
- [ ] Tampilkan NLTK vs SpaCy side-by-side
- [ ] Highlight perbedaan token antar dua tokenizer

### Commit 16 — `[Karin] UI: word cloud dan chart TF-IDF`
- [ ] Integrasi word cloud di frontend (via WordCloud python atau d3-cloud.js)
- [ ] Bar chart top-N TF-IDF terms menggunakan Chart.js
- [ ] Tabel perbandingan TF-IDF vs BoW
- [ ] Tampilkan similar words dari Word2Vec
- [ ] Buat `app/static/js/main.js` untuk handle semua interaksi UI

---

## FASE 5 — Integrasi & Finalisasi (Bersama)

### Commit 17 — `[Bersama] Integration: merge branch dan end-to-end test`
- [ ] Merge `satria/pipeline` dan `karin/nlp` ke branch `integration`
- [ ] Jalankan pipeline penuh dari query input sampai visualisasi tampil
- [ ] Perbaiki semua error integrasi
- [ ] Pastikan PySpark pipeline benar-benar digunakan (bukan fallback ke pandas)

### Commit 18 — `[Bersama] Integration: bug fix dan polish`
- [ ] Test dengan berbagai query topik
- [ ] Perbaiki edge case (query tidak ada hasil, post terlalu pendek setelah cleaning, dll.)
- [ ] Tambah loading state di UI saat pipeline berjalan
- [ ] Cek performa: berapa lama pipeline untuk 100 post, 500 post

### Commit 19 — `[Bersama] Docs: README lengkap dan instruksi setup`
- [ ] Update `README.md` dengan:
  - Cara install semua dependensi
  - Cara download SpaCy model (`python -m spacy download id_core_news_sm`)
  - Cara set environment variable untuk Twitter API
  - Cara menjalankan aplikasi
  - Screenshot tampilan UI
- [ ] Push ke `main`

### Commit 20 — `[Bersama] Final: laporan, PPT, dan video`
- [ ] Tambah folder `docs/` di repo
- [ ] Simpan file laporan PDF di `docs/laporan.pdf`
- [ ] Simpan file PPT di `docs/presentasi.pptx`
- [ ] Simpan link video di `docs/video_link.txt`
- [ ] Tag release: `git tag v1.0.0`
- [ ] Push tag ke GitHub: `git push origin v1.0.0`

---

## Ringkasan Pembagian Commit

| Commit | Siapa | Fase |
|--------|-------|------|
| 1–2    | Bersama | Setup awal |
| 3–4    | Satria | Crawling |
| 5–6    | Satria | Cleaning + PySpark |
| 7–8    | Karin  | Tokenizer + Stemmer |
| 9–10   | Satria | TF-IDF komputasi |
| 11–12  | Karin  | TF-IDF analisis + Word2Vec |
| 13     | Satria | Flask API |
| 14–16  | Karin  | Flask UI |
| 17–19  | Bersama | Integrasi + docs |
| 20     | Bersama | Final deliverable |

---

## Cara Menggunakan File Ini Saat Prompt AI

Setiap kali memulai sesi baru untuk mengerjakan satu commit, gunakan format ini:

```
Saya [Satria/Karin] mengerjakan proyek Text Mining Twitter.
Baca konteks di: REQUIREMENTS.md, DESIGN.md, TASKS.md

Sekarang saya akan mengerjakan:
[Commit N] — [judul commit]

[tempel isi task dari commit ini]

Tolong bantu saya implement [nama modul/fungsi] sesuai spesifikasi di DESIGN.md.
```

Dengan format ini, AI akan tahu persis scope yang sedang dikerjakan dan tidak akan
membuat sesuatu yang sudah jadi tanggung jawab orang lain.
