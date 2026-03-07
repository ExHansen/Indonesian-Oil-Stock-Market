"""
predictor.py
============
Modul prediksi harga saham menggunakan model yang sudah dilatih.
Menyatukan pipeline lengkap: load data → feature engineering → prediksi.

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import pandas as pd
import numpy as np
from typing import Optional, Dict, Tuple

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import FEATURE_COLUMNS, TARGET_COLUMN, MODELS_DIR, DATA_DIR
from utils.helpers import setup_logger
from src.train_model import ModelTrainer
from src.evaluate_model import ModelEvaluator

logger = setup_logger(__name__)


class StockPredictor:
    """
    Kelas high-level untuk prediksi harga saham secara end-to-end.

    Menggabungkan ModelTrainer, ModelEvaluator, dan FeatureEngineer
    ke dalam satu antarmuka yang mudah digunakan di dashboard.

    Attributes
    ----------
    ticker   : str          — Kode ticker saham
    trainer  : ModelTrainer — Instance trainer model
    evaluator: ModelEvaluator — Instance evaluator
    """

    def __init__(self, ticker: str = "XOM"):
        """
        Inisialisasi StockPredictor.

        Parameters
        ----------
        ticker : str — Kode ticker saham
        """
        self.ticker    = ticker.upper()
        self.trainer   = ModelTrainer(ticker)
        self.evaluator = ModelEvaluator()
        self._results: Dict = {}

    def run_full_pipeline(
        self,
        feature_df: pd.DataFrame,
    ) -> Dict:
        """
        Jalankan pipeline prediksi lengkap:
        load data → split → train → predict → evaluate.

        Parameters
        ----------
        feature_df : pd.DataFrame — Dataset fitur hasil feature engineering

        Returns
        -------
        dict — Hasil lengkap: prediksi, metrik, model info
        """
        from src.feature_engineering import FeatureEngineer

        # Feature engineering sudah dilakukan di luar
        # Ambil X, y dari feature_df
        available_features = [f for f in FEATURE_COLUMNS if f in feature_df.columns]

        X = feature_df[available_features].fillna(0)
        y = feature_df[TARGET_COLUMN]

        # Hapus NaN
        valid_mask = X.notna().all(axis=1) & y.notna()
        X = X[valid_mask]
        y = y[valid_mask]

        if len(X) < 50:
            raise ValueError("Data terlalu sedikit untuk training (min 50 baris).")

        # Train/test split
        self.trainer.prepare_data(X, y, available_features)

        # Latih semua model
        self.trainer.train_all()

        # Prediksi
        X_test, y_test = self.trainer.get_test_data()
        predictions    = self.trainer.predict_all()

        # Evaluasi
        test_dates = y_test.index if isinstance(y_test.index, pd.DatetimeIndex) else None
        eval_results = self.evaluator.evaluate_all(predictions, y_test.values, test_dates)

        # Simpan model
        model_paths = self.trainer.save_models()

        # Susun hasil
        best_model = self.evaluator.get_best_model()
        self._results = {
            "ticker":          self.ticker,
            "feature_names":   available_features,
            "X_train":         self.trainer.X_train,
            "X_test":          X_test,
            "y_train":         self.trainer.y_train,
            "y_test":          y_test,
            "predictions":     predictions,
            "eval_results":    eval_results,
            "best_model":      best_model,
            "model_paths":     model_paths,
            "comparison_table":self.evaluator.get_comparison_table(),
        }

        logger.info(f"Pipeline selesai. Best model: {best_model}")
        return self._results

    def predict_next_price(
        self,
        feature_df: pd.DataFrame,
        model_name: str = "RandomForest",
    ) -> Dict:
        """
        Prediksi harga saham berikutnya dari data terkini.

        Parameters
        ----------
        feature_df : pd.DataFrame — Dataset fitur terkini
        model_name : str          — Model yang digunakan

        Returns
        -------
        dict — {'predicted_price': float, 'current_price': float,
                'change': float, 'change_pct': float}
        """
        if not self.trainer.models:
            logger.warning("Model belum dilatih. Menggunakan model tersimpan.")
            try:
                self.trainer.models[model_name] = ModelTrainer.load_model(
                    self.ticker, model_name
                )
            except FileNotFoundError:
                raise RuntimeError(
                    "Model belum tersedia. Jalankan run_full_pipeline() terlebih dahulu."
                )

        available_features = [f for f in FEATURE_COLUMNS if f in feature_df.columns]
        last_row = feature_df[available_features].iloc[[-1]].fillna(0)

        predicted_price = float(self.trainer.predict(model_name, last_row)[0])
        current_price   = float(feature_df["Close"].iloc[-1])

        change     = predicted_price - current_price
        change_pct = (change / current_price) * 100 if current_price != 0 else 0

        return {
            "predicted_price": round(predicted_price, 2),
            "current_price":   round(current_price, 2),
            "change":          round(change, 2),
            "change_pct":      round(change_pct, 4),
            "direction":       "📈 Naik" if change > 0 else "📉 Turun",
            "model_used":      model_name,
        }

    def get_prediction_dataframe(self, model_name: str = "RandomForest") -> pd.DataFrame:
        """
        Kembalikan DataFrame berisi nilai aktual vs prediksi pada test set.

        Parameters
        ----------
        model_name : str — Nama model

        Returns
        -------
        pd.DataFrame — DataFrame dengan kolom actual dan predicted
        """
        if not self._results:
            raise RuntimeError("Pipeline belum dijalankan.")

        eval_result = self._results["eval_results"].get(model_name, {})
        return eval_result.get("predictions_df", pd.DataFrame())

    @property
    def results(self) -> Dict:
        """Kembalikan hasil pipeline terakhir."""
        return self._results
