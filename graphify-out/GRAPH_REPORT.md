# Graph Report - text-mining-preprocessing  (2026-05-30)

## Corpus Check
- 22 files · ~7,695 words
- Verdict: corpus is large enough that graph structure adds value.

## Summary
- 154 nodes · 264 edges · 13 communities detected
- Extraction: 77% EXTRACTED · 23% INFERRED · 0% AMBIGUOUS · INFERRED: 62 edges (avg confidence: 0.8)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- [[_COMMUNITY_Community 0|Community 0]]
- [[_COMMUNITY_Community 1|Community 1]]
- [[_COMMUNITY_Community 2|Community 2]]
- [[_COMMUNITY_Community 3|Community 3]]
- [[_COMMUNITY_Community 4|Community 4]]
- [[_COMMUNITY_Community 5|Community 5]]
- [[_COMMUNITY_Community 6|Community 6]]
- [[_COMMUNITY_Community 7|Community 7]]
- [[_COMMUNITY_Community 15|Community 15]]
- [[_COMMUNITY_Community 16|Community 16]]
- [[_COMMUNITY_Community 17|Community 17]]
- [[_COMMUNITY_Community 18|Community 18]]
- [[_COMMUNITY_Community 19|Community 19]]

## God Nodes (most connected - your core abstractions)
1. `process()` - 15 edges
2. `$()` - 14 edges
3. `clean_post()` - 14 edges
4. `render()` - 12 edges
5. `normalize_slang()` - 9 edges
6. `compute_tfidf()` - 9 edges
7. `train_word2vec()` - 8 edges
8. `onSubmit()` - 7 edges
9. `show()` - 7 edges
10. `crawl_posts()` - 7 edges

## Surprising Connections (you probably didn't know these)
- `compute_tfidf()` --calls--> `sample_tfidf_df()`  [INFERRED]
  app/features/tfidf.py → tests/test_tfidf_analysis.py
- `main()` --calls--> `crawl_posts()`  [INFERRED]
  test_run.py → app/pipeline/crawling.py
- `clean_post()` --calls--> `test_clean_removes_url_http()`  [INFERRED]
  app/pipeline/cleaning.py → tests/test_cleaning.py
- `clean_post()` --calls--> `test_clean_removes_url_www()`  [INFERRED]
  app/pipeline/cleaning.py → tests/test_cleaning.py
- `clean_post()` --calls--> `test_clean_removes_mention()`  [INFERRED]
  app/pipeline/cleaning.py → tests/test_cleaning.py

## Communities

### Community 0 - "Community 0"
Cohesion: 0.14
Nodes (24): clean_post(), load_slang_dict(), normalize_slang(), _strip_emoji(), test_clean_collapses_repeated_chars(), test_clean_handles_empty_and_none(), test_clean_keeps_alphanumeric_and_apostrophe(), test_clean_lowercases_text() (+16 more)

### Community 1 - "Community 1"
Cohesion: 0.24
Nodes (19): $(), el(), fail(), hide(), indexById(), onStageTab(), onSubmit(), render() (+11 more)

### Community 2 - "Community 2"
Cohesion: 0.15
Nodes (16): test_build_vocabulary_sorted_by_frequency(), test_compute_idf_invalid_mode(), test_compute_idf_smooth_vs_standard(), test_compute_idf_standard_zero_df(), test_compute_tf_invalid_mode(), test_compute_tf_log_norm_monotonic(), test_compute_tf_raw_count(), test_compute_tfidf_schema() (+8 more)

### Community 3 - "Community 3"
Cohesion: 0.23
Nodes (11): ensure_indexes(), get_client(), get_db(), get_posts(), save_analysis(), save_preprocessed(), save_tfidf(), _vec_to_dict() (+3 more)

### Community 4 - "Community 4"
Cohesion: 0.17
Nodes (13): sample_tfidf_df(), test_compare_bow_tfidf(), test_compute_similarity(), test_compute_similarity_sorted(), test_extract_top_n(), compare_bow_tfidf(), compute_similarity(), extract_top_n() (+5 more)

### Community 5 - "Community 5"
Cohesion: 0.28
Nodes (12): check_data_quality(), crawl_posts(), _crawl_via_youtube(), _enforce_schema(), _extract_video_id(), _is_indonesian(), _load_from_sample(), log_quality_summary() (+4 more)

### Community 6 - "Community 6"
Cohesion: 0.3
Nodes (9): test_get_similar_words(), test_get_similar_words_unknown_word(), test_save_and_load_model(), test_train_word2vec(), test_train_word2vec_empty_sentences(), get_similar_words(), load_model(), save_model() (+1 more)

### Community 7 - "Community 7"
Cohesion: 0.31
Nodes (9): _spark_session(), build_pipeline(), get_or_create_spark(), register_udfs(), run_pipeline(), _to_spark_df(), _ask(), _ask_int() (+1 more)

### Community 15 - "Community 15"
Cohesion: 1.0
Nodes (1): Convert SparseVector menjadi pasangan (term, score).

### Community 16 - "Community 16"
Cohesion: 1.0
Nodes (1): Ambil top-N term TF-IDF tertinggi dari seluruh dokumen.

### Community 17 - "Community 17"
Cohesion: 1.0
Nodes (1): Bandingkan total Bag-of-Words vs TF-IDF score.

### Community 18 - "Community 18"
Cohesion: 1.0
Nodes (1): Hitung cosine similarity antar dua SparseVector.

### Community 19 - "Community 19"
Cohesion: 1.0
Nodes (1): Hitung cosine similarity antar dokumen berdasarkan TF-IDF vector.

## Knowledge Gaps
- **9 isolated node(s):** `Convert SparseVector menjadi pasangan (term, score).`, `Ambil top-N term TF-IDF tertinggi dari seluruh dokumen.`, `Bandingkan total Bag-of-Words vs TF-IDF score.`, `Top-K dokumen paling mirip per dokumen, berbasis cosine similarity.      Memakai`, `Convert SparseVector menjadi pasangan (term, score).` (+4 more)
  These have ≤1 connection - possible missing edges or undocumented components.
- **Thin community `Community 15`** (1 nodes): `Convert SparseVector menjadi pasangan (term, score).`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 16`** (1 nodes): `Ambil top-N term TF-IDF tertinggi dari seluruh dokumen.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 17`** (1 nodes): `Bandingkan total Bag-of-Words vs TF-IDF score.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 18`** (1 nodes): `Hitung cosine similarity antar dua SparseVector.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.
- **Thin community `Community 19`** (1 nodes): `Hitung cosine similarity antar dokumen berdasarkan TF-IDF vector.`
  Too small to be a meaningful cluster - may be noise or needs more connections extracted.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `process()` connect `Community 3` to `Community 2`, `Community 4`, `Community 5`, `Community 6`, `Community 7`?**
  _High betweenness centrality (0.424) - this node is a cross-community bridge._
- **Why does `run_pipeline()` connect `Community 7` to `Community 3`?**
  _High betweenness centrality (0.214) - this node is a cross-community bridge._
- **Why does `register_udfs()` connect `Community 7` to `Community 0`?**
  _High betweenness centrality (0.199) - this node is a cross-community bridge._
- **Are the 12 inferred relationships involving `process()` (e.g. with `crawl_posts()` and `save_raw_posts()`) actually correct?**
  _`process()` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Are the 12 inferred relationships involving `clean_post()` (e.g. with `test_clean_removes_url_http()` and `test_clean_removes_url_www()`) actually correct?**
  _`clean_post()` has 12 INFERRED edges - model-reasoned connections that need verification._
- **Are the 7 inferred relationships involving `normalize_slang()` (e.g. with `register_udfs()` and `test_normalize_slang_basic()`) actually correct?**
  _`normalize_slang()` has 7 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Convert SparseVector menjadi pasangan (term, score).`, `Ambil top-N term TF-IDF tertinggi dari seluruh dokumen.`, `Bandingkan total Bag-of-Words vs TF-IDF score.` to the rest of the system?**
  _9 weakly-connected nodes found - possible documentation gaps or missing edges._