"""
evaluate_model.py
=================
Modul evaluasi performa model Machine Learning.

Metrik yang digunakan:
- MAE  (Mean Absolute Error)
- MSE  (Mean Squared Error)
- RMSE (Root Mean Squared Error)
- R²   (Coefficient of Determination)
- MAPE (Mean Absolute Percentage Error)

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, List
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import setup_logger

logger = setup_logger(__name__)


class ModelEvaluator:
    """
    Kelas untuk mengevaluasi performa model prediksi saham.

    Attributes
    ----------
    results : dict — Menyimpan semua hasil evaluasi
    """

    def __init__(self):
        """Inisialisasi ModelEvaluator."""
        self.results: Dict[str, Dict] = {}

    # ─────────────────────────────────────────
    # EVALUASI SATU MODEL
    # ─────────────────────────────────────────
    def evaluate(
        self,
        model_name: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        dates: pd.DatetimeIndex = None,
    ) -> Dict:
        """
        Hitung semua metrik evaluasi untuk satu model.

        Parameters
        ----------
        model_name : str           — Nama model
        y_true     : np.ndarray    — Nilai aktual
        y_pred     : np.ndarray    — Nilai prediksi
        dates      : DatetimeIndex — Index tanggal (opsional)

        Returns
        -------
        dict — Dictionary berisi semua metrik evaluasi
        """
        y_true = np.array(y_true).flatten()
        y_pred = np.array(y_pred).flatten()

        # Hitung metrik utama
        mae  = mean_absolute_error(y_true, y_pred)
        mse  = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        r2   = r2_score(y_true, y_pred)
        mape = self._mape(y_true, y_pred)

        # Metrik tambahan
        residuals     = y_true - y_pred
        max_error     = float(np.max(np.abs(residuals)))
        mean_residual = float(np.mean(residuals))

        # Directional Accuracy: apakah arah pergerakan benar?
        direction_correct = np.sum(
            np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))
        )
        direction_accuracy = direction_correct / (len(y_true) - 1) * 100

        result = {
            "model":              model_name,
            "mae":                round(mae, 4),
            "mse":                round(mse, 4),
            "rmse":               round(rmse, 4),
            "r2":                 round(r2, 4),
            "mape":               round(mape, 4),
            "max_error":          round(max_error, 4),
            "mean_residual":      round(mean_residual, 4),
            "direction_accuracy": round(direction_accuracy, 2),
            "n_samples":          len(y_true),
        }

        self.results[model_name] = result

        # Log hasil
        logger.info(
            f"[{model_name}] MAE={mae:.4f} | RMSE={rmse:.4f} | "
            f"R²={r2:.4f} | MAPE={mape:.2f}% | Dir.Acc={direction_accuracy:.1f}%"
        )

        # Simpan prediksi vs aktual
        pred_df = pd.DataFrame({
            "actual":    y_true,
            "predicted": y_pred,
            "error":     residuals,
            "abs_error": np.abs(residuals),
        })
        if dates is not None and len(dates) == len(pred_df):
            pred_df.index = dates

        result["predictions_df"] = pred_df
        return result

    def evaluate_all(
        self,
        predictions: Dict[str, np.ndarray],
        y_true: np.ndarray,
        dates: pd.DatetimeIndex = None,
    ) -> Dict[str, Dict]:
        """
        Evaluasi semua model sekaligus.

        Parameters
        ----------
        predictions : dict         — {model_name: y_pred}
        y_true      : np.ndarray   — Nilai aktual
        dates       : DatetimeIndex — Index tanggal

        Returns
        -------
        dict — Hasil evaluasi semua model
        """
        logger.info("=== Mengevaluasi semua model ===")
        for model_name, y_pred in predictions.items():
            self.evaluate(model_name, y_true, y_pred, dates)
        return self.results

    # ─────────────────────────────────────────
    # METRIK KUSTOM
    # ─────────────────────────────────────────
    def _mape(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """
        Hitung Mean Absolute Percentage Error (MAPE).

        Parameters
        ----------
        y_true : np.ndarray — Nilai aktual
        y_pred : np.ndarray — Nilai prediksi

        Returns
        -------
        float — MAPE dalam persen
        """
        mask = y_true != 0
        return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

    # ─────────────────────────────────────────
    # TABEL PERBANDINGAN
    # ─────────────────────────────────────────
    def get_comparison_table(self) -> pd.DataFrame:
        """
        Buat tabel perbandingan performa semua model.

        Returns
        -------
        pd.DataFrame — Tabel perbandingan dengan kolom metrik
        """
        if not self.results:
            return pd.DataFrame()

        rows = []
        for name, result in self.results.items():
            rows.append({
                "Model":            result["model"],
                "MAE":              result["mae"],
                "MSE":              result["mse"],
                "RMSE":             result["rmse"],
                "R² Score":         result["r2"],
                "MAPE (%)":         result["mape"],
                "Dir. Accuracy (%)":result["direction_accuracy"],
                "Samples":          result["n_samples"],
            })

        df = pd.DataFrame(rows)
        df = df.sort_values("R² Score", ascending=False)
        return df.reset_index(drop=True)

    def get_best_model(self) -> str:
        """
        Tentukan model terbaik berdasarkan R² score.

        Returns
        -------
        str — Nama model dengan R² tertinggi
        """
        if not self.results:
            raise RuntimeError("Belum ada hasil evaluasi.")

        best = max(self.results.items(), key=lambda x: x[1]["r2"])
        logger.info(f"Model terbaik: {best[0]} (R²={best[1]['r2']:.4f})")
        return best[0]

    def get_summary_text(self) -> str:
        """
        Buat ringkasan evaluasi dalam bentuk teks.

        Returns
        -------
        str — Ringkasan perbandingan model
        """
        if not self.results:
            return "Belum ada hasil evaluasi."

        lines = ["=== RINGKASAN EVALUASI MODEL ===\n"]
        for name, result in self.results.items():
            lines.append(f"Model: {name}")
            lines.append(f"  MAE  = {result['mae']:.4f}")
            lines.append(f"  RMSE = {result['rmse']:.4f}")
            lines.append(f"  R²   = {result['r2']:.4f}")
            lines.append(f"  MAPE = {result['mape']:.2f}%")
            lines.append(f"  Directional Accuracy = {result['direction_accuracy']:.1f}%\n")

        best = self.get_best_model()
        lines.append(f"🏆 Model Terbaik: {best} (R²={self.results[best]['r2']:.4f})")
        return "\n".join(lines)

    def print_report(self) -> None:
        """Cetak laporan evaluasi lengkap ke console."""
        print(self.get_summary_text())
        print("\n=== TABEL PERBANDINGAN ===")
        print(self.get_comparison_table().to_string(index=False))
