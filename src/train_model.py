"""
train_model.py
==============
Modul pelatihan model Machine Learning untuk prediksi harga saham.

Model yang digunakan:
1. Linear Regression  — Baseline model sederhana
2. Random Forest      — Ensemble model yang lebih powerful
3. Gradient Boosting  — Non-linear advanced model
4. LSTM              — Deep Learning untuk temporal pattern

Pipeline:
- Preprocessing data (scaling)
- Train/Test split
- Training model
- Evaluasi performa
- Simpan model ke disk

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    LSTM_BATCH_SIZE,
    LSTM_EPOCHS,
    LSTM_SEQUENCE_LENGTH,
    MODELS_DIR,
    RANDOM_STATE,
    RF_MAX_DEPTH,
    RF_MIN_SAMPLES_SPLIT,
    RF_N_ESTIMATORS,
    TEST_SIZE,
)
from utils.helpers import ensure_dir, setup_logger

logger = setup_logger(__name__)

# Try import LSTM module (optional dependency)
try:
    from src.lstm_model import LSTMStockPredictor, train_lstm_model

    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    logger.warning("LSTM tidak tersedia. TensorFlow belum terinstall.")


class ModelTrainer:
    """
    Kelas untuk melatih dan mengevaluasi model prediksi harga saham.

    Attributes
    ----------
    ticker    : str          — Kode ticker saham
    X_train   : pd.DataFrame — Fitur training
    X_test    : pd.DataFrame — Fitur testing
    y_train   : pd.Series    — Target training
    y_test    : pd.Series    — Target testing
    models    : dict         — Dictionary model yang sudah dilatih
    """

    def __init__(self, ticker: str = "XOM"):
        """
        Inisialisasi ModelTrainer.

        Parameters
        ----------
        ticker : str — Kode ticker saham
        """
        self.ticker = ticker.upper()
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.models = {}
        self.scalers = {}
        self.feature_names: List[str] = []

    # ─────────────────────────────────────────
    # PERSIAPAN DATA
    # ─────────────────────────────────────────
    def prepare_data(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        feature_names: List[str] = None,
        test_size: float = TEST_SIZE,
    ) -> None:
        """
        Lakukan train/test split pada dataset.

        Parameters
        ----------
        X             : pd.DataFrame — Matriks fitur
        y             : pd.Series    — Vektor target
        feature_names : List[str]    — Nama-nama fitur
        test_size     : float        — Proporsi data test (default: 0.2)
        """
        # Pastikan tidak ada NaN
        X = X.fillna(0)
        y = y.fillna(method="ffill")

        # PENTING: Untuk data time-series, jangan acak urutan!
        # Gunakan data terbaru sebagai test set
        split_idx = int(len(X) * (1 - test_size))

        self.X_train = X.iloc[:split_idx]
        self.X_test = X.iloc[split_idx:]
        self.y_train = y.iloc[:split_idx]
        self.y_test = y.iloc[split_idx:]
        self.feature_names = feature_names or list(X.columns)

        logger.info(
            f"Data split — Train: {len(self.X_train)} | Test: {len(self.X_test)} "
            f"({test_size * 100:.0f}% test)"
        )

    # ─────────────────────────────────────────
    # PELATIHAN MODEL
    # ─────────────────────────────────────────
    def train_linear_regression(self) -> Pipeline:
        """
        Latih model Linear Regression dengan StandardScaler.

        Returns
        -------
        sklearn.Pipeline — Pipeline model yang sudah dilatih
        """
        logger.info("[LinearRegression] Memulai pelatihan ...")

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", LinearRegression()),
            ]
        )

        pipeline.fit(self.X_train, self.y_train)
        self.models["LinearRegression"] = pipeline

        # Cross-validation score
        cv_scores = cross_val_score(
            pipeline, self.X_train, self.y_train, cv=5, scoring="r2"
        )
        logger.info(
            f"[LinearRegression] Selesai. "
            f"CV R² = {cv_scores.mean():.4f} ± {cv_scores.std():.4f}"
        )
        return pipeline

    def train_random_forest(self) -> Pipeline:
        """
        Latih model Random Forest Regressor.

        Returns
        -------
        sklearn.Pipeline — Pipeline model yang sudah dilatih
        """
        logger.info(f"[RandomForest] Memulai pelatihan ({RF_N_ESTIMATORS} trees) ...")

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=RF_N_ESTIMATORS,
                        max_depth=RF_MAX_DEPTH,
                        min_samples_split=RF_MIN_SAMPLES_SPLIT,
                        n_jobs=-1,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

        pipeline.fit(self.X_train, self.y_train)
        self.models["RandomForest"] = pipeline

        # Feature importance
        rf_model = pipeline.named_steps["model"]
        importances = pd.Series(
            rf_model.feature_importances_, index=self.feature_names
        ).sort_values(ascending=False)

        logger.info(
            f"[RandomForest] Selesai. Top-3 fitur: {list(importances.head(3).index)}"
        )
        return pipeline

    def train_gradient_boosting(self) -> Pipeline:
        """
        Latih model Gradient Boosting Regressor sebagai model tambahan.

        Returns
        -------
        sklearn.Pipeline — Pipeline model yang sudah dilatih
        """
        logger.info("[GradientBoosting] Memulai pelatihan ...")

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "model",
                    GradientBoostingRegressor(
                        n_estimators=100,
                        learning_rate=0.1,
                        max_depth=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        )

        pipeline.fit(self.X_train, self.y_train)
        self.models["GradientBoosting"] = pipeline

        logger.info("[GradientBoosting] Selesai.")
        return pipeline

    def train_all(self, include_lstm: bool = False) -> Dict[str, Pipeline]:
        """
        Latih semua model yang tersedia.

        Parameters
        ----------
        include_lstm : bool — Apakah LSTM ikut dilatih (default: False, karena butuh waktu lama)

        Returns
        -------
        dict — Dictionary {nama_model: pipeline}
        """
        if self.X_train is None:
            raise RuntimeError("Data belum disiapkan. Panggil prepare_data() dulu.")

        logger.info("=== Memulai pelatihan semua model ML (tradisional) ===")
        self.train_linear_regression()
        self.train_random_forest()
        self.train_gradient_boosting()

        # LSTM dilatih terpisah karena butuh waktu lebih lama
        if include_lstm:
            logger.info(
                "LSTM training diminta, tapi akan dilatih terpisah via train_lstm_for_ticker()"
            )

        logger.info(
            f"=== Semua model ML selesai dilatih: {list(self.models.keys())} ==="
        )
        return self.models

    # ─────────────────────────────────────────
    # PREDIKSI
    # ─────────────────────────────────────────
    def predict(self, model_name: str, X: pd.DataFrame = None) -> np.ndarray:
        """
        Lakukan prediksi menggunakan model tertentu.

        Parameters
        ----------
        model_name : str         — Nama model ('LinearRegression', 'RandomForest', dll.)
        X          : pd.DataFrame — Data fitur (default: X_test)

        Returns
        -------
        np.ndarray — Array hasil prediksi
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' belum dilatih.")

        X_input = X if X is not None else self.X_test
        X_input = X_input.fillna(0)
        return self.models[model_name].predict(X_input)

    def predict_all(self) -> Dict[str, np.ndarray]:
        """
        Prediksi menggunakan semua model.

        Returns
        -------
        dict — Dictionary {nama_model: array_prediksi}
        """
        predictions = {}
        for name in self.models:
            predictions[name] = self.predict(name)
        return predictions

    # ─────────────────────────────────────────
    # SIMPAN & MUAT MODEL
    # ─────────────────────────────────────────
    def save_models(self) -> Dict[str, str]:
        """
        Simpan semua model yang sudah dilatih ke disk menggunakan joblib.

        Returns
        -------
        dict — Dictionary {nama_model: path_file}
        """
        ensure_dir(MODELS_DIR)
        saved_paths = {}

        for name, model in self.models.items():
            filename = f"{self.ticker}_{name}_model.pkl"
            path = os.path.join(MODELS_DIR, filename)
            joblib.dump(model, path)
            saved_paths[name] = path
            logger.info(f"Model '{name}' disimpan: {path}")

        # Simpan metadata
        metadata = {
            "ticker": self.ticker,
            "feature_names": self.feature_names,
            "train_size": len(self.X_train),
            "test_size": len(self.X_test),
            "saved_at": datetime.now().isoformat(),
            "models": list(self.models.keys()),
        }
        meta_path = os.path.join(MODELS_DIR, f"{self.ticker}_metadata.json")
        import json

        with open(meta_path, "w") as f:
            json.dump(metadata, f, indent=2)

        return saved_paths

    @staticmethod
    def load_model(ticker: str, model_name: str) -> Any:
        """
        Muat model dari disk.

        Parameters
        ----------
        ticker     : str — Kode ticker saham
        model_name : str — Nama model

        Returns
        -------
        sklearn.Pipeline — Model yang dimuat
        """
        path = os.path.join(MODELS_DIR, f"{ticker}_{model_name}_model.pkl")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model tidak ditemukan: {path}")
        model = joblib.load(path)
        logger.info(f"Model '{model_name}' dimuat dari: {path}")
        return model

    # ─────────────────────────────────────────
    # GETTER
    # ─────────────────────────────────────────
    def get_feature_importance(self, model_name: str = "RandomForest") -> pd.Series:
        """
        Ambil feature importance dari model (untuk Random Forest / Gradient Boosting).

        Parameters
        ----------
        model_name : str — Nama model

        Returns
        -------
        pd.Series — Feature importance (diurutkan descending)
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' belum tersedia.")

        pipeline = self.models[model_name]
        ml_model = pipeline.named_steps["model"]

        if not hasattr(ml_model, "feature_importances_"):
            raise AttributeError(
                f"Model '{model_name}' tidak memiliki feature_importances_."
            )

        return pd.Series(
            ml_model.feature_importances_,
            index=self.feature_names,
        ).sort_values(ascending=False)

    def get_test_data(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Kembalikan data test untuk evaluasi eksternal.

        Returns
        -------
        Tuple[pd.DataFrame, pd.Series] — (X_test, y_test)
        """
        return self.X_test, self.y_test


# ═════════════════════════════════════════════════════════════════
# FUNGSI TRAINING LSTM (TERPISAH)
# ═════════════════════════════════════════════════════════════════
def train_lstm_for_ticker(
    feature_df: pd.DataFrame,
    ticker: str,
    sequence_length: int = LSTM_SEQUENCE_LENGTH,
    epochs: int = LSTM_EPOCHS,
    batch_size: int = LSTM_BATCH_SIZE,
    test_split: float = TEST_SIZE,
) -> Optional[Dict]:
    """
    Latih model LSTM untuk ticker tertentu.

    Fungsi ini terpisah dari ModelTrainer karena LSTM punya arsitektur
    dan requirement yang berbeda (sequence-based, bukan tabular).

    Parameters
    ----------
    feature_df      : pd.DataFrame — Dataset dengan fitur lengkap
    ticker          : str — Kode ticker saham
    sequence_length : int — Panjang lookback window (default: 30)
    epochs          : int — Jumlah epoch training (default: 50)
    batch_size      : int — Batch size (default: 32)
    test_split      : float — Proporsi data test (default: 0.2)

    Returns
    -------
    dict — {
        'lstm_model': LSTMStockPredictor,
        'metrics': dict dengan train/test MAE, RMSE, R²,
        'y_test': array nilai aktual,
        'y_pred': array nilai prediksi,
    }
    atau None jika LSTM tidak tersedia
    """
    if not LSTM_AVAILABLE:
        logger.warning(
            "LSTM tidak dapat dilatih karena TensorFlow tidak tersedia.\n"
            "Install dengan: pip install tensorflow>=2.13.0"
        )
        return None

    try:
        logger.info("=" * 70)
        logger.info(f"MEMULAI TRAINING LSTM — {ticker}")
        logger.info("=" * 70)

        # Gunakan helper function dari lstm_model.py
        lstm_predictor, metrics = train_lstm_model(
            df=feature_df,
            ticker=ticker,
            sequence_length=sequence_length,
            epochs=epochs,
            batch_size=batch_size,
            test_split=test_split,
        )

        logger.info("=" * 70)
        logger.info(f"✓ LSTM Training Selesai — {ticker}")
        logger.info(f"  Test MAE  : {metrics['test_mae']:.4f}")
        logger.info(f"  Test RMSE : {metrics['test_rmse']:.4f}")
        logger.info(f"  Test R²   : {metrics['test_r2']:.4f}")
        logger.info("=" * 70)

        return {
            "lstm_model": lstm_predictor,
            "metrics": metrics,
            "y_test": metrics["y_test"],
            "y_pred": metrics["y_pred"],
        }

    except Exception as e:
        logger.error(f"Error saat training LSTM: {e}", exc_info=True)
        return None
