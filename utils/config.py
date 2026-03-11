"""
config.py
=========
Konfigurasi global untuk sistem analisis saham berbasis AI.
Berisi konstanta, pengaturan API, dan parameter model.

Penulis: Skripsi D3 Sistem Informasi
Topik  : Artificial Intelligence untuk Analisis Saham
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Muat environment variables dari file .env di root proyek (override supaya selalu segar)
_ENV_PATH = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=_ENV_PATH, override=True)

# ─────────────────────────────────────────────
# 1. KONFIGURASI API KEYS
# ─────────────────────────────────────────────
GNEWS_API_KEY = os.getenv("GNEWS_API_KEY", "your_gnews_api_key_here")
NEWSDATA_API_KEY = os.getenv("NEWSDATA_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "your_gemini_api_key_here")
GROQ_KEY = os.getenv("GROQ_API_KEY", "your_groq_api_key_here")
GROQ_API_KEY = GROQ_KEY

# ─────────────────────────────────────────────
# 2. KONFIGURASI DATA SAHAM
# ─────────────────────────────────────────────
# Daftar ticker saham sektor Oil & Gas (Fokus Indonesia & Global)
STOCK_TICKERS = {
    "MEDC.JK": "Medco Energi Internasional Tbk",
    "PGAS.JK": "Perusahaan Gas Negara Tbk",
    "ELSA.JK": "Elnusa Tbk",
    "ENRG.JK": "Energi Mega Persada Tbk",
    "SHEL.L": "Shell plc",
}

# Default ticker yang ditampilkan saat aplikasi pertama dibuka
DEFAULT_TICKER = "MEDC.JK"

from datetime import datetime

# Rentang waktu historis untuk pengambilan data
HISTORICAL_PERIOD = "10y"  # 10 tahun
START_DATE = "2014-01-01"
END_DATE = datetime.now().strftime("%Y-%m-%d")

# Interval data (daily)
DATA_INTERVAL = "1d"

# ─────────────────────────────────────────────
# 3. KONFIGURASI BERITA
# ─────────────────────────────────────────────
# Query default (fallback) untuk semua saham migas
NEWS_QUERIES = [
    "harga minyak dunia",
    "oil price outlook",
    "SKK Migas",
    "minyak gas Indonesia",
    "OPEC production cut",
]

# Query isu global makro & geopolitik yang mempengaruhi migas
GLOBAL_NEWS_QUERIES = [
    "oil price war",
    "middle east conflict oil supply",
    "OPEC+ production decision",
    "geopolitical risk energy market",
    "russia ukraine war oil gas",
]

# ─────────────────────────────────────────────────────────────
# Mapping query berita per ticker saham
# Setiap ticker punya query lokal (Bahasa Indonesia) + internasional (Bahasa Inggris)
# ─────────────────────────────────────────────────────────────
TICKER_NEWS_QUERIES: dict = {
    "MEDC.JK": [
        "Medco Energi saham",
        "MEDC MedcoEnergi",
        "Medco oil gas Indonesia",
        "harga minyak dunia 2025",
        "MedcoEnergi stock forecast",
    ],
    "ELSA.JK": [
        "Elnusa saham ELSA",
        "Elnusa pengeboran minyak",
        "Elnusa oil services Indonesia",
        "oil services Indonesia 2025",
    ],
    "PGAS.JK": [
        "Perusahaan Gas Negara PGAS",
        "PGN distribusi gas bumi",
        "Indonesia natural gas pipeline",
        "gas price Indonesia 2025",
    ],
    "AKRA.JK": [
        "AKR Corporindo AKRA saham",
        "AKR distribusi energi Indonesia",
        "Indonesia fuel distribution",
    ],
    "PTBA.JK": [
        "Bukit Asam PTBA saham",
        "batubara Indonesia ekspor",
        "Indonesia coal mining 2025",
        "coal price outlook Indonesia",
    ],
    "ADRO.JK": [
        "Adaro Energy ADRO saham",
        "Adaro coal mining Indonesia",
        "batubara Adaro ekspor",
        "Indonesia coal export price",
    ],
    "ENRG.JK": [
        "Energi Mega Persada ENRG",
        "EMP minyak gas Indonesia",
        "Energi Mega Persada stock",
    ],
}


def get_news_queries_for_ticker(ticker: str) -> list:
    """
    Dapatkan daftar query berita yang relevan untuk ticker tertentu.
    Menggabungkan query spesifik ticker + query umum internasional.
    """
    ticker_upper = ticker.upper()
    specific = TICKER_NEWS_QUERIES.get(ticker_upper, [])

    # Jika tidak ada mapping spesifik, coba buat query dari ticker name
    if not specific:
        # Ambil nama perusahaan dari ticker (hapus .JK)
        base_name = ticker_upper.replace(".JK", "").replace(".ID", "")
        specific = [
            f"{base_name} saham Indonesia",
            f"{base_name} stock price",
            f"{base_name} oil gas",
        ]

    # Tambahkan query umum migas sebagai konteks
    general = [
        "harga minyak dunia",
        "oil price forecast",
        "Indonesia energy stocks",
    ]

    # Gabung, hilangkan duplikat, batasi 8 query
    combined = list(dict.fromkeys(specific + general))
    return combined[:8]


NEWS_LANGUAGE = "id"
NEWS_COUNTRY = "id"
NEWS_SORT_BY = "publishedAt"
NEWS_PAGE_SIZE = 100  # Maksimal artikel per request

# ─────────────────────────────────────────────
# 4. KONFIGURASI FEATURE ENGINEERING
# ─────────────────────────────────────────────
MA_SHORT_WINDOW = 7  # Moving average jangka pendek (hari)
MA_LONG_WINDOW = 30  # Moving average jangka panjang (hari)
VOLATILITY_WINDOW = 7  # Rolling volatility window (hari)
MOMENTUM_WINDOW = 10  # Momentum window (hari)

# ─────────────────────────────────────────────
# 5. KONFIGURASI MACHINE LEARNING
# ─────────────────────────────────────────────
TEST_SIZE = 0.2  # 20% data untuk testing
RANDOM_STATE = 42  # Seed untuk reproducibility
TARGET_COLUMN = "next_close"

# Fitur yang digunakan sebagai input model
FEATURE_COLUMNS = [
    "Open",
    "High",
    "Low",
    "Volume",
    "daily_return",
    "ma_7",
    "ma_30",
    "rolling_volatility",
    "momentum",
    "sentiment_score",
]

# Hyperparameter Random Forest
RF_N_ESTIMATORS = 100
RF_MAX_DEPTH = 10
RF_MIN_SAMPLES_SPLIT = 5

# ─────────────────────────────────────────────
# 5.1 KONFIGURASI LSTM (Long Short-Term Memory)
# ─────────────────────────────────────────────
LSTM_SEQUENCE_LENGTH = 30  # Panjang lookback window (30 hari)
LSTM_EPOCHS = 50  # Jumlah epoch training
LSTM_BATCH_SIZE = 32  # Ukuran batch untuk training
LSTM_VALIDATION_SPLIT = 0.2  # Proporsi data validasi saat training

# ─────────────────────────────────────────────
# 5.2 KONFIGURASI HYBRID ENSEMBLE
# ─────────────────────────────────────────────
# Bobot untuk weighted average dari semua model
# Total bobot harus = 1.0
HYBRID_WEIGHTS = {
    "LSTM": 0.40,  # Terbaik untuk temporal pattern
    "GradientBoosting": 0.30,  # Terbaik untuk non-linear tabular
    "RandomForest": 0.20,  # Robust, anti-overfit
    "LinearRegression": 0.10,  # Baseline stabilizer
}

# Mode tuning bobot: "manual" atau "auto"
# - manual: gunakan HYBRID_WEIGHTS di atas
# - auto: hitung bobot berdasarkan inverse MAE masing-masing model
HYBRID_WEIGHT_MODE = "manual"

# ─────────────────────────────────────────────
# 6. PATH DIREKTORI
# ─────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# ─────────────────────────────────────────────
# 7. KONFIGURASI AI (GEMINI & GROQ)
# ─────────────────────────────────────────────
# -- Gemini --
GEMINI_MODEL_NAME = "gemini-1.5-flash-latest"
GEMINI_MAX_TOKENS = 1024
GEMINI_TEMPERATURE = 0.7

# -- Groq --

GROQ_MODEL_NAME = "llama-3.3-70b-versatile"
GROQ_MAX_TOKENS = 2048
GROQ_TEMPERATURE = 0.7

# ─────────────────────────────────────────────
# 8. KONFIGURASI DASHBOARD
# ─────────────────────────────────────────────
DASHBOARD_TITLE = "📊 Stock AI Analysis System — Oil & Gas Sector"
DASHBOARD_ICON = "📈"
CHART_THEME = "plotly_dark"
PRIMARY_COLOR = "#00d4ff"
SECONDARY_COLOR = "#ff6b6b"
SUCCESS_COLOR = "#00ff88"
WARNING_COLOR = "#ffd700"
