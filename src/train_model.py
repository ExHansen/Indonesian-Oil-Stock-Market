"""
train_model.py
==============
Modul pelatihan model Machine Learning untuk prediksi harga saham.

Model yang digunakan:
1. Linear Regression  — Baseline model sederhana
2. Random Forest      — Ensemble model yang lebih powerful

Pipeline:
- Preprocessing data (scaling)
- Train/Test split
- Training model
- Evaluasi performa
- Simpan model ke disk

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Tuple, Any, List
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from datetime import datetime

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import (
    TEST_SIZE, RANDOM_STATE, MODELS_DIR,
    RF_N_ESTIMATORS, RF_MAX_DEPTH, RF_MIN_SAMPLES_SPLIT
)
from utils.helpers import setup_logger, ensure_dir

logger = setup_logger(__name__)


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
        self.ticker   = ticker.upper()
        self.X_train  = None
        self.X_test   = None
        self.y_train  = None
        self.y_test   = None
        self.models   = {}
        self.scalers  = {}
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
        self.X_test  = X.iloc[split_idx:]
        self.y_train = y.iloc[:split_idx]
        self.y_test  = y.iloc[split_idx:]
        self.feature_names = feature_names or list(X.columns)

        logger.info(
            f"Data split — Train: {len(self.X_train)} | Test: {len(self.X_test)} "
            f"({test_size*100:.0f}% test)"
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

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  LinearRegression()),
        ])

        pipeline.fit(self.X_train, self.y_train)
        self.models["LinearRegression"] = pipeline

        # Cross-validation score
        cv_scores = cross_val_score(
            pipeline, self.X_train, self.y_train,
            cv=5, scoring="r2"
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

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  RandomForestRegressor(
                n_estimators     = RF_N_ESTIMATORS,
                max_depth        = RF_MAX_DEPTH,
                min_samples_split= RF_MIN_SAMPLES_SPLIT,
                n_jobs           = -1,
                random_state     = RANDOM_STATE,
            )),
        ])

        pipeline.fit(self.X_train, self.y_train)
        self.models["RandomForest"] = pipeline

        # Feature importance
        rf_model = pipeline.named_steps["model"]
        importances = pd.Series(
            rf_model.feature_importances_,
            index=self.feature_names
        ).sort_values(ascending=False)

        logger.info(f"[RandomForest] Selesai. Top-3 fitur: {list(importances.head(3).index)}")
        return pipeline

    def train_gradient_boosting(self) -> Pipeline:
        """
        Latih model Gradient Boosting Regressor sebagai model tambahan.

        Returns
        -------
        sklearn.Pipeline — Pipeline model yang sudah dilatih
        """
        logger.info("[GradientBoosting] Memulai pelatihan ...")

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("model",  GradientBoostingRegressor(
                n_estimators = 100,
                learning_rate= 0.1,
                max_depth    = 4,
                random_state = RANDOM_STATE,
            )),
        ])

        pipeline.fit(self.X_train, self.y_train)
        self.models["GradientBoosting"] = pipeline

        logger.info("[GradientBoosting] Selesai.")
        return pipeline

    def train_all(self) -> Dict[str, Pipeline]:
        """
        Latih semua model yang tersedia.

        Returns
        -------
        dict — Dictionary {nama_model: pipeline}
        """
        if self.X_train is None:
            raise RuntimeError("Data belum disiapkan. Panggil prepare_data() dulu.")

        logger.info("=== Memulai pelatihan semua model ===")
        self.train_linear_regression()
        self.train_random_forest()
        self.train_gradient_boosting()
        logger.info(f"=== Semua model selesai dilatih: {list(self.models.keys())} ===")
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
            "ticker":        self.ticker,
            "feature_names": self.feature_names,
            "train_size":    len(self.X_train),
            "test_size":     len(self.X_test),
            "saved_at":      datetime.now().isoformat(),
            "models":        list(self.models.keys()),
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
            raise AttributeError(f"Model '{model_name}' tidak memiliki feature_importances_.")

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
