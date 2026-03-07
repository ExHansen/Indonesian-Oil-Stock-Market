"""
feature_engineering.py
======================
Modul rekayasa fitur (feature engineering) untuk menggabungkan
data saham dengan data sentimen berita.

Fitur yang ditambahkan:
- Daily Return         : Persentase perubahan harga harian
- Moving Average 7     : Rata-rata bergerak 7 hari
- Moving Average 30    : Rata-rata bergerak 30 hari
- Rolling Volatility   : Volatilitas bergulir 7 hari
- Momentum             : Momentum harga 10 hari
- Sentiment Score      : Skor sentimen berita harian

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, List

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    MA_SHORT_WINDOW, MA_LONG_WINDOW,
    VOLATILITY_WINDOW, MOMENTUM_WINDOW,
    DATA_DIR, FEATURE_COLUMNS, TARGET_COLUMN
)
from utils.helpers import setup_logger

logger = setup_logger(__name__)


class FeatureEngineer:
    """
    Kelas untuk membangun dataset fitur gabungan saham + sentimen.

    Attributes
    ----------
    stock_df     : pd.DataFrame — Data historis saham
    sentiment_df : pd.DataFrame — Data sentimen berita harian
    feature_df   : pd.DataFrame — Dataset fitur hasil olahan
    """

    def __init__(
        self,
        stock_df: pd.DataFrame,
        sentiment_df: Optional[pd.DataFrame] = None,
    ):
        """
        Inisialisasi FeatureEngineer.

        Parameters
        ----------
        stock_df     : pd.DataFrame — Data OHLCV saham
        sentiment_df : pd.DataFrame — Agregasi sentimen harian (opsional)
        """
        self.stock_df     = stock_df.copy()
        self.sentiment_df = sentiment_df
        self.feature_df: Optional[pd.DataFrame] = None

    # ─────────────────────────────────────────
    # FITUR TEKNIKAL SAHAM
    # ─────────────────────────────────────────
    def add_technical_features(self) -> pd.DataFrame:
        """
        Tambahkan indikator teknikal ke data saham.

        Returns
        -------
        pd.DataFrame — DataFrame dengan fitur teknikal tambahan
        """
        df = self.stock_df.copy()

        # Pastikan index adalah DatetimeIndex
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        close = df["Close"]
        volume = df["Volume"]

        # 1. Daily Return (persentase perubahan harian)
        df["daily_return"] = close.pct_change() * 100
        logger.info("✓ Daily Return ditambahkan.")

        # 2. Moving Average Jangka Pendek (7 hari)
        df[f"ma_{MA_SHORT_WINDOW}"] = close.rolling(window=MA_SHORT_WINDOW).mean()
        logger.info(f"✓ Moving Average {MA_SHORT_WINDOW} hari ditambahkan.")

        # 3. Moving Average Jangka Panjang (30 hari)
        df[f"ma_{MA_LONG_WINDOW}"] = close.rolling(window=MA_LONG_WINDOW).mean()
        logger.info(f"✓ Moving Average {MA_LONG_WINDOW} hari ditambahkan.")

        # 4. Rolling Volatility (standar deviasi return bergulir)
        df["rolling_volatility"] = (
            df["daily_return"].rolling(window=VOLATILITY_WINDOW).std()
        )
        logger.info(f"✓ Rolling Volatility {VOLATILITY_WINDOW} hari ditambahkan.")

        # 5. Momentum (selisih harga saat ini vs N hari lalu)
        df["momentum"] = close - close.shift(MOMENTUM_WINDOW)
        logger.info(f"✓ Momentum {MOMENTUM_WINDOW} hari ditambahkan.")

        # 6. Exponential Moving Average (EMA 12 dan EMA 26)
        df["ema_12"] = close.ewm(span=12, adjust=False).mean()
        df["ema_26"] = close.ewm(span=26, adjust=False).mean()

        # 7. MACD (Moving Average Convergence Divergence)
        df["macd"] = df["ema_12"] - df["ema_26"]
        df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
        logger.info("✓ MACD ditambahkan.")

        # 8. RSI (Relative Strength Index)
        df["rsi"] = self._calculate_rsi(close, period=14)
        logger.info("✓ RSI 14 ditambahkan.")

        # 9. Bollinger Bands
        bb_mean = close.rolling(window=20).mean()
        bb_std  = close.rolling(window=20).std()
        df["bb_upper"] = bb_mean + (2 * bb_std)
        df["bb_lower"] = bb_mean - (2 * bb_std)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / bb_mean
        logger.info("✓ Bollinger Bands ditambahkan.")

        # 10. Volume MA
        df["volume_ma_7"] = volume.rolling(window=7).mean()
        df["volume_change"] = volume.pct_change() * 100

        # 11. Price Gap (High - Low)
        df["price_gap"] = df["High"] - df["Low"]
        df["price_gap_pct"] = df["price_gap"] / close * 100

        # 12. Target: harga Close besok (untuk prediksi)
        df["next_close"] = close.shift(-1)

        self.stock_df = df
        logger.info(f"Total fitur teknikal: {len(df.columns)} kolom")
        return df

    def _calculate_rsi(self, prices: pd.Series, period: int = 14) -> pd.Series:
        """
        Hitung Relative Strength Index (RSI).

        Parameters
        ----------
        prices : pd.Series — Series harga penutupan
        period : int       — Periode RSI (default: 14)

        Returns
        -------
        pd.Series — RSI values (0-100)
        """
        delta = prices.diff()
        gain  = delta.clip(lower=0)
        loss  = -delta.clip(upper=0)

        avg_gain = gain.rolling(window=period).mean()
        avg_loss = loss.rolling(window=period).mean()

        rs  = avg_gain / avg_loss.replace(0, np.nan)
        rsi = 100 - (100 / (1 + rs))
        return rsi

    # ─────────────────────────────────────────
    # GABUNGKAN DENGAN SENTIMEN
    # ─────────────────────────────────────────
    def merge_with_sentiment(self) -> pd.DataFrame:
        """
        Gabungkan data saham dengan data sentimen harian.

        Sentimen berita digabungkan ke data saham berdasarkan tanggal.
        Hari tanpa berita diisi dengan nilai 0 (netral).

        Returns
        -------
        pd.DataFrame — DataFrame gabungan saham + sentimen
        """
        df = self.stock_df.copy()

        if self.sentiment_df is not None and not self.sentiment_df.empty:
            # Pastikan index sentimen adalah DatetimeIndex
            sentiment = self.sentiment_df.copy()
            if not isinstance(sentiment.index, pd.DatetimeIndex):
                sentiment.index = pd.to_datetime(sentiment.index)

            # Ambil hanya kolom yang diperlukan
            sent_cols = [c for c in ["sentiment_score", "news_count", "pos_count", "neg_count"]
                         if c in sentiment.columns]
            sentiment = sentiment[sent_cols]

            # Merge berdasarkan index tanggal
            df.index = pd.to_datetime(df.index).normalize()
            sentiment.index = pd.to_datetime(sentiment.index).normalize()

            df = df.join(sentiment, how="left")
            df["sentiment_score"] = df["sentiment_score"].fillna(0)
            df["news_count"]      = df.get("news_count", pd.Series(0, index=df.index)).fillna(0)

            logger.info(
                f"✓ Sentimen berhasil digabungkan. "
                f"{df['sentiment_score'].notna().sum()} baris memiliki data sentimen."
            )
        else:
            # Tidak ada data sentimen: isi dengan nol
            df["sentiment_score"] = 0.0
            df["news_count"] = 0
            logger.warning("Data sentimen tidak tersedia. sentiment_score diisi 0.")

        self.stock_df = df
        return df

    # ─────────────────────────────────────────
    # PIPELINE LENGKAP
    # ─────────────────────────────────────────
    def build_features(self) -> pd.DataFrame:
        """
        Jalankan pipeline lengkap feature engineering.

        Urutan:
        1. Tambah fitur teknikal
        2. Gabungkan dengan sentimen
        3. Bersihkan data (hapus NaN)
        4. Simpan ke cache

        Returns
        -------
        pd.DataFrame — Dataset siap pakai untuk Machine Learning
        """
        logger.info("=== Memulai Feature Engineering Pipeline ===")

        # Step 1: Tambah fitur teknikal
        self.add_technical_features()

        # Step 2: Gabungkan sentimen
        self.merge_with_sentiment()

        # Step 3: Bersihkan NaN
        df = self.stock_df.copy()
        initial_len = len(df)
        df = df.dropna(subset=["Close", "ma_7", "ma_30"])
        df["sentiment_score"] = df["sentiment_score"].fillna(0)
        
        # Amankan target column agar tidak ter-forward-fill pada baris terakhir (hari ini yang target esok harinya belum diketahui)
        target = df["next_close"].copy()
        
        df = df.fillna(method="ffill").fillna(0)
        
        # Kembalikan target dengan NaNs asli
        df["next_close"] = target

        cleaned_len = len(df)
        logger.info(
            f"Data cleaning: {initial_len} → {cleaned_len} baris "
            f"({initial_len - cleaned_len} baris dihapus)"
        )

        self.feature_df = df

        # Step 4: Simpan
        self._save_feature_cache(df)
        logger.info(f"=== Feature Engineering Selesai: {len(df.columns)} fitur, {len(df)} baris ===")
        return df

    def get_ml_ready_data(self) -> tuple:
        """
        Siapkan dataset X (fitur) dan y (target) untuk ML.

        Returns
        -------
        tuple — (X: pd.DataFrame, y: pd.Series, feature_names: List[str])
        """
        if self.feature_df is None:
            self.build_features()

        df = self.feature_df.copy()

        # Ambil hanya kolom fitur yang tersedia
        available_features = [f for f in FEATURE_COLUMNS if f in df.columns]
        missing_features   = [f for f in FEATURE_COLUMNS if f not in df.columns]

        if missing_features:
            logger.warning(f"Fitur tidak tersedia (akan dilewati): {missing_features}")

        X = df[available_features].copy()
        y = df[TARGET_COLUMN].copy()

        # Hapus baris dengan NaN di X atau y
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X[valid_mask]
        y = y[valid_mask]

        logger.info(f"Dataset ML siap: X={X.shape}, y={y.shape}")
        return X, y, available_features

    # ─────────────────────────────────────────
    # CACHE
    # ─────────────────────────────────────────
    def _save_feature_cache(self, df: pd.DataFrame) -> None:
        """
        Simpan dataset fitur ke CSV.

        Parameters
        ----------
        df : pd.DataFrame — Dataset fitur
        """
        os.makedirs(DATA_DIR, exist_ok=True)
        path = os.path.join(DATA_DIR, "features_combined.csv")
        df.to_csv(path)
        logger.info(f"Dataset fitur disimpan: {path}")


# ─────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    # Test dengan data dummy
    dates = pd.date_range(start="2020-01-01", periods=500, freq="B")
    np.random.seed(42)
    prices = 50 + np.cumsum(np.random.randn(500) * 0.5)

    stock_df = pd.DataFrame({
        "Open":      prices * 0.99,
        "High":      prices * 1.01,
        "Low":       prices * 0.98,
        "Close":     prices,
        "Adj Close": prices,
        "Volume":    np.random.randint(1_000_000, 10_000_000, 500),
    }, index=dates)

    # Buat data sentimen dummy
    sentiment_df = pd.DataFrame({
        "sentiment_score": np.random.uniform(-0.5, 0.5, 500),
        "news_count": np.random.randint(0, 10, 500),
    }, index=dates)

    engineer = FeatureEngineer(stock_df, sentiment_df)
    feature_df = engineer.build_features()

    print("\n=== KOLOM FITUR ===")
    print(list(feature_df.columns))
    print(f"\nShape: {feature_df.shape}")
    print("\n=== 5 BARIS PERTAMA ===")
    print(feature_df[["Close", "daily_return", "ma_7", "ma_30", "momentum", "sentiment_score"]].head())
