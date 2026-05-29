# Smoke test interaktif: input query/jumlah/tanggal dari terminal,
# crawl -> pipeline -> simpan ke data/sample/sample_preprocessed.csv.

from pyspark.sql import functions as F

from app.pipeline.crawling import crawl_posts
from app.pipeline.spark_pipeline import get_or_create_spark, run_pipeline


def _ask(prompt, default=None):
    suffix = f" [{default}]" if default else ""
    raw = input(f"{prompt}{suffix}: ").strip()
    if raw:
        return raw
    return default or ""


def _ask_int(prompt, default):
    while True:
        raw = _ask(prompt, default)
        try:
            return int(raw)
        except ValueError:
            print("  -> harus angka, coba lagi.")


def main():
    query = _ask("Query topik", "review iphone")
    max_results = _ask_int("Jumlah data (max_results)", 100)
    videos_per_query = _ask_int("Jumlah video per query", 5)
    start_date = _ask("Tanggal mulai (YYYY-MM-DD, kosong=skip)") or None
    end_date = _ask("Tanggal akhir (YYYY-MM-DD, kosong=skip)") or None

    raw = crawl_posts(
        query=query,
        max_results=max_results,
        videos_per_query=videos_per_query,
        start_date=start_date,
        end_date=end_date,
    )
    print(f"Crawled {len(raw)} rows untuk query={query!r}")

    spark = get_or_create_spark()
    try:
        pre = run_pipeline(spark, raw)
        flat = pre.select(
            "id_str",
            "text",
            "cleaned_text",
            F.concat_ws("|", "tokens_nltk").alias("tokens_nltk"),
            F.concat_ws("|", "tokens_spacy").alias("tokens_spacy"),
            F.concat_ws("|", "tokens_stemmed").alias("tokens_stemmed"),
        )
        pdf = flat.toPandas()
        pdf.to_csv("data/sample/sample_preprocessed.csv", index=False)
        print("Saved -> data/sample/sample_preprocessed.csv")
        print(pdf.head(5).to_string())
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
