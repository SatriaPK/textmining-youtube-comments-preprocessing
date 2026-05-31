# REQUIREMENTS.md
# Text Mining & Preprocessing — YouTube Comments (Indonesia)
# (sample dataset Twitter/X tetap dipertahankan untuk testing offline)

> Dokumen ini adalah sumber kebenaran tunggal untuk seluruh ketentuan proyek.
> Setiap kali memulai sesi baru, baca file ini bersama DESIGN.md dan TASKS.md.

---

## Konteks Proyek

Proyek kelompok 2 orang (Satria & Karin) untuk mata kuliah Big Data / Hadoop & Spark.
Topik: **Text Mining dan Preprocessing** menggunakan dataset hasil crawling
social media Bahasa Indonesia.

**Catatan source data:** Spec awal pakai Twitter/X, tetapi Twitter API resmi
berbayar sejak 2023, actor pihak ketiga (Apify) butuh subscription, dan
Reddit script app sulit didapat. Live crawling dialihkan ke **komentar
YouTube** via `youtube-comment-downloader` (scraping tanpa auth/API key),
dengan keyword search via `yt-dlp` (`ytsearchN:<query>`). Sumber ini gratis,
casual Bahasa Indonesia, dan volume besar — cocok untuk text mining. Sample
dataset Twitter (890 post) tetap dipertahankan di `data/sample/sample_posts.csv`
untuk testing offline dan sebagai dataset pendamping.

**Nama anggota:**
- Satria — Backend, Data Pipeline, PySpark
- Karin — NLP, Feature Extraction, Flask UI

---

## Batasan Topik (DILARANG disentuh)

Topik berikut dikerjakan kelompok lain. Proyek ini tidak boleh masuk ke domain ini:

- Sentiment Analysis
- Named Entity Recognition (NER)
- Trending Topic Detection
- Social Media Data Characteristic

---

## Ketentuan Wajib dari Dosen

| Komponen | Detail |
|---|---|
| Pipeline preprocessing | End-to-end: cleaning → tokenisasi → normalisasi → stemming |
| Feature Extraction | TF-IDF **dan** Word2Vec, keduanya diimplementasikan **dan dibandingkan** |
| PySpark Integration | Semua tahap pipeline harus berjalan di atas PySpark |
| Flask Interactivity | Toggle per tahap, before/after view, word cloud |
| Laporan | Dokumen tertulis |
| Presentasi | File PPT |
| Video | Rekaman demo dan penjelasan |

---

## Stack Teknologi

| Layer | Teknologi |
|---|---|
| Language | Python 3.10+ |
| Big Data | PySpark (pyspark) |
| NLP — tokenisasi | NLTK, SpaCy (`id_core_news_sm`) |
| NLP — stemming | PySastrawi |
| NLP — embedding | Gensim (Word2Vec) |
| Feature extraction | Spark MLlib (TF-IDF), Gensim (Word2Vec) |
| Web framework | Flask |
| Crawling | youtube-comment-downloader + yt-dlp (search) — tanpa auth/API key |
| Visualisasi | Chart.js (frontend), WordCloud (python, untuk generate) |
| Dependensi tambahan | pandas, scikit-learn (cosine similarity), emoji, regex |

---

## Kriteria Penilaian

1. **Kelengkapan Pipeline** — semua tahap cleaning, tokenisasi, stemming ada dan berjalan
2. **Feature Extraction** — TF-IDF & Word2Vec diimplementasikan dan dibandingkan secara eksplisit
3. **PySpark Integration** — pipeline berjalan terdistribusi, bukan hanya pandas biasa
4. **Flask Interactivity** — toggle per tahap, before/after view, word cloud tampil di UI
5. **Laporan & Presentasi** — laporan tertulis, file PPT, dan video demo

---

## Input & Output Sistem

### Input
- Query topik dari user (via form di Flask UI) — keyword pencarian atau URL/ID video YouTube langsung
- Jumlah video per query (default 5)
- Sort komentar: `recent` atau `popular`
- Filter tanggal opsional (start/end)
- Alternatif: upload file CSV dataset (sample Twitter atau dump YouTube comment)

### Output per Tahap
| Tahap | Output |
|---|---|
| Raw data | DataFrame mentah: `id`, `text`, `created_at`, `user` |
| After cleaning | Teks tanpa URL, mention, hashtag, emoji, karakter berulang |
| After tokenisasi | List token per post (NLTK vs SpaCy, ditampilkan berdampingan) |
| After stemming | List token bentuk dasar (PySastrawi) |
| TF-IDF | Sparse matrix + top-N terms per post |
| Word2Vec | Vektor per kata + daftar kata semantically similar |
| Perbandingan | Tabel TF-IDF vs BoW, visualisasi bar chart & word cloud |

---

## Scope yang Disepakati

Yang **ada** di proyek ini:
- Preprocessing pipeline lengkap (cleaning, tokenisasi, normalisasi, stemming)
- Perbandingan NLTK vs SpaCy untuk tokenisasi
- TF-IDF (komputasi + visualisasi + perbandingan dengan BoW)
- Word2Vec (pelatihan + similarity)
- Document similarity berbasis cosine
- PySpark untuk semua tahap pipeline
- Flask UI interaktif dengan word cloud dan chart

Yang **tidak ada** (sengaja dikecualikan):
- Sentiment Analysis
- Klasifikasi atau labeling post
- Topic modelling (LDA, dst.)
- Real-time stream processing
- IndoBERT atau model transformer berat
