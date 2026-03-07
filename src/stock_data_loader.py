"""
stock_data_loader.py
====================
Modul pengambilan data historis saham dari Yahoo Finance
menggunakan library yfinance.

Fitur:
- Mengambil data OHLCV (Open, High, Low, Close, Volume)
- Mendukung multiple ticker sekaligus
- Penyimpanan cache ke CSV
- Validasi data otomatis

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import pandas as pd
import numpy as np
import yfinance as yf
from typing import Optional, List, Dict
from datetime import datetime

# Import utilitas internal
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    START_DATE, END_DATE, DATA_INTERVAL, DATA_DIR, STOCK_TICKERS
)
from utils.helpers import setup_logger, ensure_dir, save_dataframe, load_dataframe

# Inisialisasi logger
logger = setup_logger(__name__)


class StockDataLoader:
    """
    Kelas untuk mengambil dan mengelola data historis saham.

    Attributes
    ----------
    ticker     : str          — Kode saham (e.g., 'XOM')
    start_date : str          — Tanggal mulai ('YYYY-MM-DD')
    end_date   : str          — Tanggal akhir ('YYYY-MM-DD')
    interval   : str          — Interval data (e.g., '1d')
    data       : pd.DataFrame — Data saham hasil pengambilan
    """

    def __init__(
        self,
        ticker: str,
        start_date: str = START_DATE,
        end_date: str = END_DATE,
        interval: str = DATA_INTERVAL,
    ):
        """
        Inisialisasi StockDataLoader.

        Parameters
        ----------
        ticker     : str — Kode ticker saham
        start_date : str — Tanggal awal historis
        end_date   : str — Tanggal akhir historis
        interval   : str — Interval data ('1d', '1wk', '1mo')
        """
        self.ticker     = ticker.upper()
        self.start_date = start_date
        self.end_date   = end_date
        self.interval   = interval
        self.data: Optional[pd.DataFrame] = None
        self._cache_path = os.path.join(DATA_DIR, f"{self.ticker}_historical.csv")

    # ─────────────────────────────────────────
    # PENGAMBILAN DATA UTAMA
    # ─────────────────────────────────────────
    def fetch(self, use_cache: bool = True) -> pd.DataFrame:
        """
        Ambil data historis saham dari Yahoo Finance atau cache lokal.

        Parameters
        ----------
        use_cache : bool — Gunakan data cache jika tersedia (default: True)

        Returns
        -------
        pd.DataFrame — DataFrame berisi data OHLCV saham
        """
        # Coba muat dari cache terlebih dahulu
        if use_cache:
            cached = load_dataframe(self._cache_path)
            if cached is not None and not cached.empty:
                # Periksa apakah cache sudah up-to-date (data hari ini sudah ada)
                last_cached_date = pd.to_datetime(cached.index[-1]).date()
                today = datetime.now().date()
                # Jika data lebih dari 1 hari stale, paksa download ulang
                if last_cached_date >= today:
                    logger.info(f"[{self.ticker}] Cache up-to-date ({last_cached_date}). Menggunakan cache.")
                    self.data = cached
                    return self.data
                else:
                    logger.info(f"[{self.ticker}] Cache kadaluarsa ({last_cached_date}). Download data terbaru...")

        # Ambil data dari Yahoo Finance
        logger.info(f"[{self.ticker}] Mengambil data dari Yahoo Finance ...")
        try:
            raw = yf.download(
                tickers   = self.ticker,
                start     = self.start_date,
                end       = self.end_date,
                interval  = self.interval,
                auto_adjust = False,
                progress  = False,
            )

            if raw.empty:
                raise ValueError(f"Tidak ada data yang ditemukan untuk ticker '{self.ticker}'")

            # Normalisasi kolom (flatten multi-level index jika ada)
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.get_level_values(0)

            # Pastikan semua kolom OHLCV ada
            required_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            for col in required_cols:
                if col not in raw.columns:
                    raw[col] = np.nan

            self.data = raw[required_cols].copy()
            self.data.index.name = "Date"
            self.data = self.data.dropna(subset=["Close"])

            # Simpan ke cache
            ensure_dir(DATA_DIR)
            save_dataframe(self.data, DATA_DIR, f"{self.ticker}_historical.csv")
            logger.info(
                f"[{self.ticker}] {len(self.data)} baris data berhasil diambil "
                f"({self.start_date} → {self.end_date})"
            )
            return self.data

        except Exception as e:
            logger.error(f"[{self.ticker}] Gagal mengambil data: {e}")
            raise

    # ─────────────────────────────────────────
    # INFORMASI SAHAM
    # ─────────────────────────────────────────
    def get_company_info(self) -> Dict:
        """
        Ambil informasi umum perusahaan dari Yahoo Finance.

        Returns
        -------
        dict — Informasi perusahaan (nama, sektor, market cap, dll.)
        """
        try:
            ticker_obj = yf.Ticker(self.ticker)
            info = ticker_obj.info
            return {
                "name":        info.get("longName", self.ticker),
                "sector":      info.get("sector", "N/A"),
                "industry":    info.get("industry", "N/A"),
                "market_cap":  info.get("marketCap", 0),
                "pe_ratio":    info.get("trailingPE", 0),
                "52w_high":    info.get("fiftyTwoWeekHigh", 0),
                "52w_low":     info.get("fiftyTwoWeekLow", 0),
                "avg_volume":  info.get("averageVolume", 0),
                "description": info.get("longBusinessSummary", "")[:300],
            }
        except Exception as e:
            logger.warning(f"[{self.ticker}] Gagal ambil info perusahaan: {e}")
            return {"name": self.ticker}

    # ─────────────────────────────────────────
    # STATISTIK DESKRIPTIF
    # ─────────────────────────────────────────
    def get_statistics(self) -> Dict:
        """
        Hitung statistik deskriptif dari data harga Close.

        Returns
        -------
        dict — Statistik: mean, std, min, max, median, dll.
        """
        if self.data is None:
            raise RuntimeError("Data belum dimuat. Panggil fetch() terlebih dahulu.")

        close = self.data["Close"]
        returns = close.pct_change().dropna()

        return {
            "ticker":       self.ticker,
            "total_records": len(self.data),
            "date_start":   str(self.data.index[0].date()),
            "date_end":     str(self.data.index[-1].date()),
            "price_mean":   round(float(close.mean()), 2),
            "price_std":    round(float(close.std()), 2),
            "price_min":    round(float(close.min()), 2),
            "price_max":    round(float(close.max()), 2),
            "price_median": round(float(close.median()), 2),
            "price_current":round(float(close.iloc[-1]), 2),
            "return_mean":  round(float(returns.mean() * 100), 4),
            "return_std":   round(float(returns.std() * 100), 4),
            "annual_return":round(float(returns.mean() * 252 * 100), 2),
            "annual_vol":   round(float(returns.std() * np.sqrt(252) * 100), 2),
        }

    # ─────────────────────────────────────────
    # FILTER DATA
    # ─────────────────────────────────────────
    def get_recent_data(self, days: int = 90) -> pd.DataFrame:
        """
        Ambil data N hari terakhir dari dataset.

        Parameters
        ----------
        days : int — Jumlah hari terakhir yang diinginkan

        Returns
        -------
        pd.DataFrame — Subset data N hari terakhir
        """
        if self.data is None:
            raise RuntimeError("Data belum dimuat. Panggil fetch() terlebih dahulu.")
        return self.data.tail(days)


# ─────────────────────────────────────────────────────────
# FUNGSI STANDALONE (untuk penggunaan sederhana)
# ─────────────────────────────────────────────────────────
def load_stock_data(
    ticker: str,
    start: str = START_DATE,
    end: str = END_DATE,
    use_cache: bool = True,
) -> pd.DataFrame:
    """
    Fungsi shortcut untuk memuat data saham satu ticker.

    Parameters
    ----------
    ticker    : str  — Kode ticker
    start     : str  — Tanggal awal
    end       : str  — Tanggal akhir
    use_cache : bool — Gunakan cache lokal

    Returns
    -------
    pd.DataFrame — Data historis saham
    """
    loader = StockDataLoader(ticker, start_date=start, end_date=end)
    return loader.fetch(use_cache=use_cache)


def load_multiple_stocks(
    tickers: List[str],
    start: str = START_DATE,
    end: str = END_DATE,
) -> Dict[str, pd.DataFrame]:
    """
    Muat data historis untuk beberapa ticker sekaligus.

    Parameters
    ----------
    tickers : List[str] — Daftar ticker saham
    start   : str       — Tanggal awal
    end     : str       — Tanggal akhir

    Returns
    -------
    dict — Dictionary {ticker: DataFrame}
    """
    results = {}
    for ticker in tickers:
        try:
            results[ticker] = load_stock_data(ticker, start=start, end=end)
            logger.info(f"✓ {ticker} berhasil dimuat")
        except Exception as e:
            logger.error(f"✗ {ticker} gagal: {e}")
    return results


# ─────────────────────────────────────────────────────────
# ENTRYPOINT (testing modul secara langsung)
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    loader = StockDataLoader("MEDC.JK")
    df = loader.fetch(use_cache=False)
    print("\n=== DATA SAMPLE ===")
    print(df.tail(5))
    print("\n=== STATISTIK ===")
    stats = loader.get_statistics()
    for k, v in stats.items():
        print(f"  {k:20s}: {v}")
    print("\n=== INFO PERUSAHAAN ===")
    info = loader.get_company_info()
    for k, v in info.items():
        if k != "description":
            print(f"  {k:20s}: {v}")
