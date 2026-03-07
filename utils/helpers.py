"""
helpers.py
==========
Fungsi-fungsi pembantu (utility functions) yang digunakan
di seluruh modul sistem analisis saham.

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Optional, Tuple


# ─────────────────────────────────────────────
# KONFIGURASI LOGGING
# ─────────────────────────────────────────────
def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Buat dan konfigurasi logger dengan format yang rapi.

    Parameters
    ----------
    name  : str  — Nama logger (biasanya __name__ dari modul pemanggil)
    level : int  — Level logging (default: INFO)

    Returns
    -------
    logging.Logger
    """
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    handler = logging.StreamHandler()
    handler.setFormatter(formatter)

    logger = logging.getLogger(name)
    logger.setLevel(level)
    if not logger.handlers:
        logger.addHandler(handler)
    return logger


# ─────────────────────────────────────────────
# UTILITAS DIREKTORI & FILE
# ─────────────────────────────────────────────
def ensure_dir(path: str) -> None:
    """
    Pastikan direktori ada; buat jika belum ada.

    Parameters
    ----------
    path : str — Path direktori yang ingin dipastikan ada
    """
    os.makedirs(path, exist_ok=True)


def save_dataframe(df: pd.DataFrame, path: str, filename: str) -> str:
    """
    Simpan DataFrame ke file CSV.

    Parameters
    ----------
    df       : pd.DataFrame — DataFrame yang akan disimpan
    path     : str          — Direktori tujuan
    filename : str          — Nama file (tanpa path)

    Returns
    -------
    str — Path lengkap file yang disimpan
    """
    ensure_dir(path)
    full_path = os.path.join(path, filename)
    df.to_csv(full_path, index=True)
    return full_path


def load_dataframe(path: str) -> Optional[pd.DataFrame]:
    """
    Muat DataFrame dari file CSV.

    Parameters
    ----------
    path : str — Path lengkap file CSV

    Returns
    -------
    pd.DataFrame | None — DataFrame hasil muat, atau None jika gagal
    """
    try:
        if os.path.exists(path):
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            return df
        return None
    except Exception as e:
        logger = setup_logger(__name__)
        logger.warning(f"Gagal memuat file {path}: {e}")
        return None


# ─────────────────────────────────────────────
# UTILITAS TANGGAL & WAKTU
# ─────────────────────────────────────────────
def get_date_range(years: int = 10) -> Tuple[str, str]:
    """
    Hitung rentang tanggal dari sekarang ke N tahun ke belakang.

    Parameters
    ----------
    years : int — Jumlah tahun ke belakang (default: 10)

    Returns
    -------
    Tuple[str, str] — (start_date, end_date) dalam format 'YYYY-MM-DD'
    """
    end_date   = datetime.today()
    start_date = end_date - timedelta(days=years * 365)
    return start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d")


def format_number(value: float, decimals: int = 2) -> str:
    """
    Format angka menjadi string yang mudah dibaca.

    Parameters
    ----------
    value    : float — Nilai angka
    decimals : int   — Jumlah desimal

    Returns
    -------
    str — String terformat
    """
    if abs(value) >= 1_000_000_000:
        return f"{value / 1_000_000_000:.{decimals}f}B"
    elif abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.{decimals}f}M"
    elif abs(value) >= 1_000:
        return f"{value / 1_000:.{decimals}f}K"
    return f"{value:.{decimals}f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """
    Format angka sebagai persentase.

    Parameters
    ----------
    value    : float — Nilai (0.05 = 5%)
    decimals : int   — Jumlah desimal

    Returns
    -------
    str — String persentase (e.g., '+5.00%')
    """
    sign = "+" if value >= 0 else ""
    return f"{sign}{value * 100:.{decimals}f}%"


# ─────────────────────────────────────────────
# UTILITAS DATA
# ─────────────────────────────────────────────
def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bersihkan DataFrame dari nilai null dan duplikat.

    Parameters
    ----------
    df : pd.DataFrame — DataFrame input

    Returns
    -------
    pd.DataFrame — DataFrame yang sudah dibersihkan
    """
    df = df.drop_duplicates()
    df = df.fillna(method="ffill").fillna(method="bfill")
    return df


def calculate_percentage_change(series: pd.Series) -> pd.Series:
    """
    Hitung persentase perubahan harian dari sebuah series.

    Parameters
    ----------
    series : pd.Series — Series data harga

    Returns
    -------
    pd.Series — Series persentase perubahan
    """
    return series.pct_change() * 100


def get_sentiment_label(score: float) -> str:
    """
    Konversi skor sentimen numerik ke label teks.

    Parameters
    ----------
    score : float — Skor sentimen (-1 hingga 1)

    Returns
    -------
    str — Label: 'Positif', 'Negatif', atau 'Netral'
    """
    if score > 0.05:
        return "Positif"
    elif score < -0.05:
        return "Negatif"
    return "Netral"


def get_trend_direction(current: float, previous: float) -> str:
    """
    Tentukan arah tren berdasarkan dua nilai.

    Parameters
    ----------
    current  : float — Nilai saat ini
    previous : float — Nilai sebelumnya

    Returns
    -------
    str — '📈 Naik', '📉 Turun', atau '➡️ Datar'
    """
    change = (current - previous) / previous * 100 if previous != 0 else 0
    if change > 0.5:
        return "📈 Naik"
    elif change < -0.5:
        return "📉 Turun"
    return "➡️ Datar"


def validate_ticker(ticker: str, valid_tickers: dict) -> bool:
    """
    Validasi apakah ticker saham tersedia dalam sistem.

    Parameters
    ----------
    ticker        : str  — Ticker yang akan divalidasi
    valid_tickers : dict — Dictionary ticker yang valid

    Returns
    -------
    bool — True jika valid, False jika tidak
    """
    return ticker.upper() in valid_tickers
