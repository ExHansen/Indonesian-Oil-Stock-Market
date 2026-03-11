"""
news_fetcher.py
===============
Modul pengambilan berita terkait emiten migas Indonesia
menggunakan GNews API.

Fitur:
- Pencarian berita berdasarkan keyword GNews
- Penyimpanan ke DataFrame
- Cache berita ke CSV
- Deduplikasi berita otomatis

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd
import requests

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    DATA_DIR,
    GLOBAL_NEWS_QUERIES,
    GNEWS_API_KEY,
    NEWS_COUNTRY,
    NEWS_LANGUAGE,
    NEWS_PAGE_SIZE,
    NEWS_QUERIES,
    NEWSDATA_API_KEY,
)
from utils.helpers import ensure_dir, setup_logger

logger = setup_logger(__name__)

# Base URL GNews API
GNEWS_API_BASE_URL = "https://gnews.io/api/v4/search"

# Base URL NewsData.io API (endpoint /market khusus berita keuangan & saham)
NEWSDATA_API_BASE_URL = "https://newsdata.io/api/1/market"


class NewsFetcher:
    """
    Kelas untuk mengambil berita dari GNews API.

    Attributes
    ----------
    api_key          : str — API key GNews
    newsdata_api_key : str — API key NewsData.io (opsional)
    language         : str — Bahasa berita ('id', 'en', dll.)
    country          : str — Negara target berita ('id', 'us', dll.)
    """

    def __init__(self, api_key: str = GNEWS_API_KEY):
        """
        Inisialisasi NewsFetcher.

        Parameters
        ----------
        api_key : str — API key GNews
        """
        self.api_key = api_key
        self.newsdata_api_key = NEWSDATA_API_KEY
        self.language = NEWS_LANGUAGE
        self.country = NEWS_COUNTRY
        self._all_articles: List[Dict] = []

    # ─────────────────────────────────────────
    # PENGAMBILAN BERITA
    # ─────────────────────────────────────────
    def fetch_by_query(
        self,
        query: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        max_results: int = 50,
    ) -> List[Dict]:
        """
        Ambil berita dari GNews API berdasarkan query pencarian.
        """
        if from_date is None:
            from_date = (datetime.today() - timedelta(days=30)).strftime("%Y-%m-%d")
        if to_date is None:
            to_date = datetime.today().strftime("%Y-%m-%d")

        # Kita akan lakukan pagination manual sampai dapat >= max_results
        # atau API tidak lagi mengembalikan artikel baru.
        collected: List[Dict] = []
        page = 1
        page_size = min(NEWS_PAGE_SIZE, 100)  # batas dari GNews

        while len(collected) < max_results:
            remaining = max_results - len(collected)
            current_max = min(page_size, remaining)

            params = {
                "q": query,
                "lang": self.language,
                "country": self.country,
                "max": current_max,
                "page": page,
                "apikey": self.api_key,
            }

            # Format ISO 8601 untuk GNews
            params["from"] = f"{from_date}T00:00:00Z"
            params["to"] = f"{to_date}T23:59:59Z"

            try:
                response = requests.get(GNEWS_API_BASE_URL, params=params, timeout=15)
                response.raise_for_status()
                data = response.json()

                if "errors" in data:
                    logger.warning(
                        f"GNews API error untuk query '{query}' (page {page}): {data.get('errors')}"
                    )
                    break

                articles = data.get("articles", []) or []
                if not articles:
                    # Tidak ada artikel lagi di halaman berikutnya
                    break

                logger.info(
                    f"Query '{query}' page {page}: {len(articles)} artikel ditemukan"
                )
                collected.extend(articles)

                # Kalau API punya batas hard (misal free plan),
                # biasanya dia akan berhenti mengembalikan artikel baru di page tertentu.
                if len(articles) < current_max:
                    # Kemungkinan besar sudah tidak ada artikel lagi.
                    break

                page += 1

            except Exception as e:
                logger.error(f"Gagal mengambil berita untuk '{query}' page {page}: {e}")
                break

        # Batasi agar tidak lebih dari max_results
        return collected[:max_results]

    def fetch_newsdata_by_query(
        self,
        query: str,
        from_date: Optional[str] = None,
        to_date: Optional[str] = None,
        max_results: int = 50,
    ) -> List[Dict]:
        """
        Ambil berita pasar/keuangan dari NewsData.io endpoint /market.

        Catatan: endpoint /market hanya mendukung berita real-time 48 jam
        terakhir dan tidak menerima parameter from_date / to_date.
        Parameter from_date & to_date di signature ini diabaikan — dipertahankan
        agar signature tetap kompatibel dengan pemanggil yang sudah ada.
        """
        if not self.newsdata_api_key:
            return []

        # Jumlah artikel per request: free plan max 10, paid max 50
        page_size = min(max_results, 10)

        collected: List[Dict] = []
        page_token: Optional[str] = None

        # NewsData.io menggunakan nextPage token untuk pagination
        while len(collected) < max_results:
            params = {
                "apikey": self.newsdata_api_key,
                "q": query,
                "language": "en,id",
                "sort": "pubdatedesc",
                "size": page_size,
            }

            # Tambahkan page token untuk halaman berikutnya
            if page_token is not None:
                params["page"] = page_token

            try:
                response = requests.get(
                    NEWSDATA_API_BASE_URL, params=params, timeout=15
                )
                response.raise_for_status()
                data = response.json()

                if data.get("status") != "success":
                    logger.warning(f"NewsData.io error untuk query '{query}': {data}")
                    break

                results = data.get("results", []) or []
                if not results:
                    break

                logger.info(
                    f"[NewsData.io] Query '{query}' page token {page_token}: {len(results)} artikel ditemukan"
                )

                # Normalisasi struktur artikel agar mirip dengan GNews
                for item in results:
                    article = {
                        "title": item.get("title", ""),
                        "description": item.get("description", "")
                        or item.get("snippet", ""),
                        "content": item.get("content", ""),
                        "url": item.get("link", ""),
                        "publishedAt": item.get("pubDate", ""),
                        "source": {
                            "name": (
                                item.get("source_id")
                                or item.get("creator")
                                or "NewsData.io"
                            )
                        },
                        "author": (item.get("creator") or ""),
                    }
                    collected.append(article)

                page_token = data.get("nextPage")
                if not page_token:
                    break

            except Exception as e:
                logger.error(f"Gagal mengambil berita NewsData.io untuk '{query}': {e}")
                break

        return collected[:max_results]

    def translate_news(
        self, articles: List[Dict], target_lang: str = "id"
    ) -> List[Dict]:
        """
        Terjemahkan judul dan deskripsi berita menggunakan AI (Gemini/Groq).
        Hanya menerjemahkan jika teks mengandung banyak karakter non-Indonesia (deteksi sederhana).
        """
        if not articles:
            return []

        from ai.ai_engine import StockAIAnalyzerEngine
        # Gunakan client AI yang sudah ada (default gemini)
        # Note: Ini memanggil LLM per batch berita untuk efisiensi

        engine_type = os.getenv("AI_ENGINE", "gemini")
        analyzer = StockAIAnalyzerEngine("AUTO", engine_type)

        translated_articles = []
        for article in articles[:10]:  # Limit 10 untuk kecepatan transalte
            title = article.get("title", "")
            desc = article.get("description", "")

            # Prompt sederhana untuk translate
            prompt = f"""
Terjemahkan teks berita saham berikut ke Bahasa Indonesia yang natural.
Cukup berikan hasilnya saja tanpa komentar tambahan.

JUDUL: {title}
DESKRIPSI: {desc}
            """.strip()

            try:
                # Kita gunakan LLM langsung untuk translate singkat
                translated_text = analyzer.llm.generate(
                    prompt, "Kamu adalah penerjemah berita keuangan profesional."
                )

                # Parsing sederhana (asumsi AI memberikan format yang bersih)
                if "JUDUL:" in translated_text and "DESKRIPSI:" in translated_text:
                    parts = translated_text.split("DESKRIPSI:")
                    new_title = parts[0].replace("JUDUL:", "").strip()
                    new_desc = parts[1].strip()
                else:
                    # Jika format tidak sesuai, gunakan seluruh hasil sebagai judul baru (deskrpsi kosongkan)
                    new_title = translated_text.strip()
                    new_desc = desc

                article["title_original"] = title
                article["title"] = new_title
                article["description"] = new_desc
            except Exception as e:
                logger.warning(f"Gagal menerjemahkan berita: {e}")

            translated_articles.append(article)

        # Tambahkan sisa artikel tanpa translate jika > 10
        translated_articles.extend(articles[10:])
        return translated_articles

    def fetch_all_queries(
        self,
        queries: List[str] = None,
        days_back: int = 30,
        max_total: int = 200,
    ) -> pd.DataFrame:
        """
        Ambil berita untuk semua query yang dikonfigurasi.
        """
        if queries is None:
            queries = NEWS_QUERIES

        from_date = (datetime.today() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        to_date = datetime.today().strftime("%Y-%m-%d")

        all_articles: List[Dict] = []
        # Gabungkan query spesifik ticker + query global geopolitik
        combined_queries = list(dict.fromkeys(list(queries) + GLOBAL_NEWS_QUERIES))

        for query in combined_queries:
            if len(all_articles) >= max_total:
                break

            remaining = max_total - len(all_articles)

            # 1) Berita kontekstual dari GNews (biasanya lokal / bahasa Indonesia)
            gnews_articles = self.fetch_by_query(
                query,
                from_date=from_date,
                to_date=to_date,
                max_results=min(NEWS_PAGE_SIZE, remaining),
            )

            # 2) Berita global dari NewsData.io (opsional)
            newsdata_articles = self.fetch_newsdata_by_query(
                query,
                from_date=from_date,
                to_date=to_date,
                max_results=remaining,
            )

            for article in gnews_articles + newsdata_articles:
                article["query_used"] = query
                all_articles.append(article)
                if len(all_articles) >= max_total:
                    break

        if not all_articles:
            logger.warning("Tidak ada artikel yang berhasil diambil.")
            return pd.DataFrame()

        df = self._articles_to_dataframe(all_articles)
        df = self._clean_news_dataframe(df)

        # Simpan ke cache
        self._save_news_cache(df)
        logger.info(f"Total berita unik: {len(df)} artikel")
        return df

    def fetch_custom_news(
        self,
        query: str,
        days_back: int = 7,
        max_results: int = 50,
    ) -> List[Dict]:
        """
        Pencarian berita kustom untuk UI:
        - Kombinasi GNews + NewsData.io
        - Fokus 7 hari terakhir
        - Limit total max_results (default 50).
        """
        from_date = (datetime.today() - timedelta(days=days_back)).strftime("%Y-%m-%d")
        to_date = datetime.today().strftime("%Y-%m-%d")

        collected: List[Dict] = []

        # 1) GNews (biasanya lokal / ID)
        gnews_articles = self.fetch_by_query(
            query,
            from_date=from_date,
            to_date=to_date,
            max_results=max_results,
        )
        collected.extend(gnews_articles)

        # 2) NewsData.io (global, en/id) jika masih kurang
        remaining = max_results - len(collected)
        if remaining > 0:
            newsdata_articles = self.fetch_newsdata_by_query(
                query,
                from_date=from_date,
                to_date=to_date,
                max_results=remaining,
            )
            collected.extend(newsdata_articles)

        # Tandai query_used untuk konsistensi downstream
        for a in collected:
            a.setdefault("query_used", query)

        return collected[:max_results]

    # ─────────────────────────────────────────
    # TRANSFORMASI DATA
    # ─────────────────────────────────────────
    def _articles_to_dataframe(self, articles: List[Dict]) -> pd.DataFrame:
        """Konversi list artikel ke DataFrame terstruktur."""
        rows = []
        for article in articles:
            rows.append(
                {
                    "title": article.get("title", ""),
                    "description": article.get("description", ""),
                    "content": article.get("content", ""),
                    "url": article.get("url", ""),
                    "published_at": article.get("publishedAt", ""),
                    "source_name": article.get("source", {}).get("name", ""),
                    "author": article.get("author", ""),
                    "query_used": article.get("query_used", ""),
                }
            )

        df = pd.DataFrame(rows)

        # Parse tanggal publikasi
        if "published_at" in df.columns:
            df["published_at"] = pd.to_datetime(
                df["published_at"], errors="coerce", utc=True
            )
            df["published_at"] = df["published_at"].dt.tz_localize(None)
            df["published_date"] = df["published_at"].dt.date

        return df

    def _clean_news_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bersihkan DataFrame berita: hapus duplikat, null, dll."""
        df = df[df["title"].notna()]
        df = df[df["title"] != "[Removed]"]
        df = df[df["title"].str.strip() != ""]

        # Hapus duplikat berdasarkan title
        df = df.drop_duplicates(subset=["title"])
        df = df.reset_index(drop=True)
        return df

    # ─────────────────────────────────────────
    # CACHE
    # ─────────────────────────────────────────
    def _save_news_cache(self, df: pd.DataFrame) -> None:
        """Simpan DataFrame berita ke file CSV lokal."""
        ensure_dir(DATA_DIR)
        path = os.path.join(DATA_DIR, "news_data.csv")
        df.to_csv(path, index=False)
        logger.info(f"Berita disimpan ke: {path}")

    def load_news_cache(self) -> Optional[pd.DataFrame]:
        """Muat berita dari cache CSV lokal (jika tersedia)."""
        path = os.path.join(DATA_DIR, "news_data.csv")
        if os.path.exists(path):
            df = pd.read_csv(path, parse_dates=["published_at"])
            logger.info(f"Berita dimuat dari cache: {len(df)} artikel")
            return df
        return None


# ─────────────────────────────────────────────────────────
# FUNGSI FALLBACK: Generate Sample News Data
# ─────────────────────────────────────────────────────────
def generate_sample_news(n: int = 50) -> pd.DataFrame:
    """Generate data berita sampel (Fokus Indonesia) saat API gagal."""
    import random
    from datetime import timedelta

    templates = [
        ("Harga Minyak Dunia Melonjak, Saham MEDC dan ELSA Ikut Terbang", "positive"),
        (
            "Produksi Migas Kuartal Ini Menurun, Emiten Energi Terkena Dampak",
            "negative",
        ),
        (
            "SKK Migas Targetkan Peningkatan Lifting Minyak Nasional Tahun Ini",
            "positive",
        ),
        ("Pertamina Temukan Cadangan Gas Baru di Blok Mahakam", "positive"),
        ("Fluktuasi Harga Minyak Mentah Bikin Investor Migas Waspada", "neutral"),
        ("MedcoEnergi (MEDC) Siap Ekspansi Sumur Baru, Optimis Laba Naik", "positive"),
        (
            "Shell Setujui Penjualan Aset Kilang Pertrokimia Sejalan Transisi Energi",
            "neutral",
        ),
        (
            "Perusahaan Gas Negara (PGAS) Perkuat Jaringan Distribusi Gas Bumi",
            "positive",
        ),
        ("Ketidakpastian Global Bayangi Sektor Migas Domestik", "negative"),
        ("Elnusa (ELSA) Raih Kontrak Baru Jasa Pengeboran Lepas Pantai", "positive"),
    ]

    rows = []
    base_date = datetime.today()

    for i in range(n):
        template = random.choice(templates)
        title, _ = template
        pub_date = base_date - timedelta(days=random.randint(0, 30))

        rows.append(
            {
                "title": title + f" (Berita Simulasi #{i + 1})",
                "description": f"Analisis detail mengenai: {title.lower()}",
                "published_at": pub_date,
                "published_date": pub_date.date(),
                "source_name": random.choice(
                    [
                        "CNBC Indonesia",
                        "Bisnis.com",
                        "Kontan",
                        "DetikFinance",
                        "Kompas.com",
                    ]
                ),
                "url": f"https://example.com/berita/{i + 1}",
                "query_used": random.choice(NEWS_QUERIES),
            }
        )

    return pd.DataFrame(rows)


# ─────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    fetcher = NewsFetcher()
    df = fetcher.load_news_cache()
    if df is None:
        if GNEWS_API_KEY and GNEWS_API_KEY != "your_gnews_api_key_here":
            df = fetcher.fetch_all_queries()
        else:
            logger.warning("API key tidak dikonfigurasi. Menggunakan data sampel.")
            df = generate_sample_news(50)

    print("\n=== SAMPLE BERITA ===")
    if not df.empty and "title" in df.columns:
        print(
            df[["title", "published_date", "source_name"]]
            .head(5)
            .to_string(index=False)
        )
        print(f"\nTotal: {len(df)} artikel")
    else:
        print("Data berita kosong.")
