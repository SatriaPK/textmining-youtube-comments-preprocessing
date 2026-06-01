# Crawling komentar YouTube via youtube-comment-downloader (tanpa auth/API key).
# Fallback ke sample CSV bila scraping gagal.
# Output DataFrame kolom: id_str, text, created_at, username.

from __future__ import annotations

import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import pandas as pd

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger(__name__)

SCHEMA_COLUMNS = ["id_str", "text", "created_at", "username"]
DEFAULT_VIDEOS_PER_QUERY = 5
SEARCH_BATCH = 20          # video tambahan tiap iterasi saat target belum penuh
MAX_VIDEOS_SCANNED = 300   # batas aman total video di-scan per request
YOUTUBE_VIDEO_ID_LEN = 11
SORT_RECENT = 1
SORT_POPULAR = 0

DEFAULT_SAMPLE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "sample" / "sample_posts.csv"
)
DEFAULT_RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"

_INDO_STOPWORDS = {
    "yang", "dan", "di", "ini", "itu", "untuk", "dengan", "tidak", "ada",
    "saya", "kamu", "kita", "akan", "sudah", "juga", "dari", "ke", "pada",
    "atau", "tapi", "karena", "kalau", "biar", "aja", "gak", "nggak", "udah",
    "jadi", "lagi", "udh", "yg", "klo", "krn", "sy", "ngga",
}


def crawl_posts(
    query: str,
    max_results: int = 100,
    *,
    csv_path: Optional[str | Path] = None,
    videos_per_query: int = DEFAULT_VIDEOS_PER_QUERY,
    sort: str = "recent",
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    start_norm = _normalize_date(start_date, "start_date")
    end_norm = _normalize_date(end_date, "end_date")
    if start_norm and end_norm and start_norm >= end_norm:
        raise ValueError(
            f"start_date ({start_norm}) harus < end_date ({end_norm})"
        )

    if query:
        try:
            df = _crawl_via_youtube(
                query=query,
                max_results=max_results,
                videos_per_query=videos_per_query,
                sort=sort,
                start_date=start_norm,
                end_date=end_norm,
            )
            logger.info(
                "Crawled %d komentar YouTube untuk query=%r (range=%s..%s)",
                len(df), query, start_norm or "*", end_norm or "*",
            )
            return _enforce_schema(df)
        except Exception as exc:
            logger.warning("YouTube gagal (%s). Fallback ke sample CSV.", exc)

    df = _load_from_sample(
        csv_path or DEFAULT_SAMPLE_PATH, query, max_results, start_norm, end_norm
    )
    logger.info(
        "Loaded %d rows dari sample untuk query=%r (range=%s..%s)",
        len(df), query, start_norm or "*", end_norm or "*",
    )
    return _enforce_schema(df)


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", (text or "").lower()).strip("_")
    return slug or "query"


def save_raw_posts(
    df: pd.DataFrame,
    query: str,
    *,
    raw_dir: Optional[str | Path] = None,
) -> Path:
    # Simpan hasil crawl MENTAH (sebelum pipeline) ke data/raw/ untuk perbandingan.
    # Disk lokal saja (gitignored), tidak ke Mongo karena raw berat.
    out_dir = Path(raw_dir) if raw_dir else DEFAULT_RAW_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"raw_{_slugify(query)}_{ts}.csv"
    df.to_csv(path, index=False)
    logger.info("Saved %d raw rows -> %s", len(df), path)
    return path


def _normalize_date(value: Optional[str], field: str) -> Optional[str]:
    if not value:
        return None
    try:
        return pd.to_datetime(value, utc=True).strftime("%Y-%m-%d")
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"{field} tidak valid ({value!r}); pakai format YYYY-MM-DD"
        ) from exc


def _crawl_via_youtube(
    *,
    query: str,
    max_results: int,
    videos_per_query: int,
    sort: str,
    start_date: Optional[str],
    end_date: Optional[str],
) -> pd.DataFrame:
    from youtube_comment_downloader import YoutubeCommentDownloader

    sort_flag = SORT_RECENT if sort.lower() == "recent" else SORT_POPULAR
    downloader = YoutubeCommentDownloader()

    start_ts = pd.Timestamp(start_date, tz="UTC") if start_date else None
    end_ts = pd.Timestamp(end_date, tz="UTC") if end_date else None

    rows: list[dict] = []

    def _harvest(video_id: str) -> None:
        # Panen komentar satu video sampai rows mencapai max_results.
        url = f"https://www.youtube.com/watch?v={video_id}"
        try:
            comments = downloader.get_comments_from_url(url, sort_by=sort_flag)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skip video %s: %s", video_id, exc)
            return

        for c in comments:
            if len(rows) >= max_results:
                break
            ts_raw = c.get("time_parsed")
            ts = (
                pd.to_datetime(ts_raw, unit="s", utc=True)
                if isinstance(ts_raw, (int, float))
                else pd.NaT
            )
            if start_ts is not None and pd.notna(ts) and ts < start_ts:
                continue
            if end_ts is not None and pd.notna(ts) and ts >= end_ts:
                continue

            text = (c.get("text") or "").strip()
            if not text:
                continue

            rows.append(
                {
                    "id_str": str(c.get("cid") or ""),
                    "text": text,
                    "created_at": ts,
                    "username": c.get("author") or "",
                }
            )

    # Query langsung video ID/URL → satu video saja.
    direct = _extract_video_id(query)
    if direct:
        _harvest(direct)
        return pd.DataFrame(rows, columns=SCHEMA_COLUMNS)

    # Keyword → iterative search: tambah video bertahap sampai max_results
    # kepenuhan atau pool video habis (dibatasi MAX_VIDEOS_SCANNED).
    seen: set[str] = set()
    search_n = max(videos_per_query, SEARCH_BATCH)
    while len(rows) < max_results and len(seen) < MAX_VIDEOS_SCANNED:
        candidates = _resolve_video_ids(query, search_n)
        fresh = [v for v in candidates if v not in seen]
        if not fresh:
            break  # search tidak memberi video baru → berhenti
        for vid in fresh:
            if len(rows) >= max_results or len(seen) >= MAX_VIDEOS_SCANNED:
                break
            seen.add(vid)
            _harvest(vid)
        search_n += SEARCH_BATCH

    if not seen:
        raise RuntimeError(f"Tidak ada video YouTube ditemukan untuk query={query!r}")

    return pd.DataFrame(rows, columns=SCHEMA_COLUMNS)


def _resolve_video_ids(query: str, n: int) -> list[str]:
    direct = _extract_video_id(query)
    if direct:
        return [direct]

    from yt_dlp import YoutubeDL

    opts = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": True,
        "skip_download": True,
        # Paksa search dari region US + English untuk mengurangi geo-bias YouTube
        # yang otherwise rangking video ID-relevan walau keyword English.
        "geo_bypass_country": "US",
        "extractor_args": {"youtube": {"lang": ["en"]}},
    }
    with YoutubeDL(opts) as ydl:
        info = ydl.extract_info(f"ytsearch{n}:{query}", download=False)

    entries = (info or {}).get("entries") or []
    return [e["id"] for e in entries if e.get("id")]


def _extract_video_id(text: str) -> Optional[str]:
    if not text:
        return None
    text = text.strip()
    if len(text) == YOUTUBE_VIDEO_ID_LEN and all(
        c.isalnum() or c in "_-" for c in text
    ):
        return text
    if "youtube.com" in text or "youtu.be" in text:
        import re

        m = re.search(r"(?:v=|youtu\.be/|/shorts/|/embed/)([A-Za-z0-9_-]{11})", text)
        if m:
            return m.group(1)
    return None


def _load_from_sample(
    csv_path: str | Path,
    query: str,
    max_results: int,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Sample CSV tidak ditemukan: {path}")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    text_col = "full_text" if "full_text" in df.columns else "text"
    df = df.rename(columns={text_col: "text"})
    if "username" not in df.columns:
        df["username"] = ""
    if "created_at" not in df.columns:
        df["created_at"] = ""

    df["created_at"] = pd.to_datetime(
        df["created_at"], errors="coerce", utc=True, format="mixed"
    )

    if start_date:
        df = df[df["created_at"] >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df[df["created_at"] < pd.Timestamp(end_date, tz="UTC")]

    if query:
        mask = df["text"].str.contains(query, case=False, na=False, regex=False)
        filtered = df[mask]
        if not filtered.empty:
            df = filtered

    df = df.head(max_results).copy()
    return df[SCHEMA_COLUMNS]


def _enforce_schema(df: pd.DataFrame) -> pd.DataFrame:
    for col in SCHEMA_COLUMNS:
        if col not in df.columns:
            df[col] = "" if col != "created_at" else pd.NaT
    df["id_str"] = df["id_str"].astype(str)
    df["text"] = df["text"].astype(str)
    df["username"] = df["username"].astype(str)
    df["created_at"] = pd.to_datetime(
        df["created_at"], errors="coerce", utc=True, format="mixed"
    )
    return df[SCHEMA_COLUMNS].reset_index(drop=True)


def check_data_quality(df: pd.DataFrame) -> dict:
    total = int(len(df))
    missing: dict[str, int] = {}
    for col in SCHEMA_COLUMNS:
        if col == "created_at":
            missing[col] = int(df[col].isna().sum())
        else:
            empty = (df[col].astype(str).str.strip() == "").sum()
            missing[col] = int(df[col].isna().sum() + empty)

    duplicates = int(df.duplicated(subset=["text"]).sum())
    text_lens = df["text"].astype(str).str.split().str.len()
    short_count = int((text_lens < 3).sum())
    non_indo = int(sum(1 for t in df["text"].astype(str) if not _is_indonesian(t)))

    return {
        "total_rows": total,
        "missing_per_column": missing,
        "duplicate_text_rows": duplicates,
        "short_text_rows": short_count,
        "likely_non_indonesian_rows": non_indo,
    }

# Deteksi Bahasa Indonesia via heuristik overlap stopword
def _is_indonesian(text: str) -> bool:
    if not text:
        return False
    tokens = {w.lower().strip(".,!?;:()\"'") for w in text.split()}
    if not tokens:
        return False
    return bool(tokens & _INDO_STOPWORDS)

# Hitung kualitas data lalu log ringkasan ke console
def log_quality_summary(df: pd.DataFrame) -> dict:
    summary = check_data_quality(df)
    logger.info(
        "Data quality: total=%d, dup=%d, short=%d, non_id=%d, missing=%s",
        summary["total_rows"],
        summary["duplicate_text_rows"],
        summary["short_text_rows"],
        summary["likely_non_indonesian_rows"],
        summary["missing_per_column"],
    )
    return summary


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(name)s :: %(message)s"
    )
    query = sys.argv[1] if len(sys.argv) > 1 else ""
    max_n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
    videos_n = int(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_VIDEOS_PER_QUERY

    print(
        f"[smoke test] query={query!r}, max_results={max_n}, "
        f"videos_per_query={videos_n}"
    )
    df = crawl_posts(query=query, max_results=max_n, videos_per_query=videos_n)
    print(df.head().to_string())
    print("Schema:", list(df.columns))
    log_quality_summary(df)