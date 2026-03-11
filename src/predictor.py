"""
predictor.py
============
Modul prediksi harga saham menggunakan model yang sudah dilatih.
Menyatukan pipeline lengkap: load data → feature engineering → prediksi.

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate_model import ModelEvaluator
from src.train_model import ModelTrainer
from utils.config import DATA_DIR, FEATURE_COLUMNS, MODELS_DIR, TARGET_COLUMN
from utils.helpers import setup_logger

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
        self.ticker = ticker.upper()
        self.trainer = ModelTrainer(ticker)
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
        predictions = self.trainer.predict_all()

        # Evaluasi
        test_dates = (
            y_test.index if isinstance(y_test.index, pd.DatetimeIndex) else None
        )
        eval_results = self.evaluator.evaluate_all(
            predictions, y_test.values, test_dates
        )

        # Simpan model
        model_paths = self.trainer.save_models()

        # Susun hasil
        best_model = self.evaluator.get_best_model()
        self._results = {
            "ticker": self.ticker,
            "feature_names": available_features,
            "X_train": self.trainer.X_train,
            "X_test": X_test,
            "y_train": self.trainer.y_train,
            "y_test": y_test,
            "predictions": predictions,
            "eval_results": eval_results,
            "best_model": best_model,
            "model_paths": model_paths,
            "comparison_table": self.evaluator.get_comparison_table(),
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
        current_price = float(feature_df["Close"].iloc[-1])

        change = predicted_price - current_price
        change_pct = (change / current_price) * 100 if current_price != 0 else 0

        return {
            "predicted_price": round(predicted_price, 2),
            "current_price": round(current_price, 2),
            "change": round(change, 2),
            "change_pct": round(change_pct, 4),
            "direction": "📈 Naik" if change > 0 else "📉 Turun",
            "model_used": model_name,
        }

    def predict_two_days(
        self,
        feature_df: pd.DataFrame,
        model_name: str = "RandomForest",
    ) -> Dict:
        """
        Prediksi dua hari ke depan berdasarkan data terakhir yang tersedia (H-1):

          - Prediksi Hari Ini (H)   : menggunakan fitur aktual terakhir (H-1)
          - Prediksi Besok  (H+1)   : menggunakan fitur sintetis yang dibangun
                                      dari harga prediksi hari ini

        Ini diperlukan karena data API biasanya baru tersedia H-1,
        sehingga "H+1" yang lama sebenarnya adalah prediksi hari ini (H),
        dan prediksi besok (H+1 sesungguhnya) membutuhkan satu langkah ekstra.

        Parameters
        ----------
        feature_df : pd.DataFrame — Dataset fitur terkini
        model_name : str          — Model yang digunakan

        Returns
        -------
        dict — {
            'today'          : dict prediksi hari ini,
            'tomorrow'       : dict prediksi besok (H+1),
            'last_data_date' : str tanggal data terakhir (H-1),
            'today_date'     : str tanggal hari ini (H),
            'tomorrow_date'  : str tanggal besok (H+1),
        }
        """
        # ── Langkah 1: Prediksi Hari Ini (H) ──────────────────────────────
        today_pred = self.predict_next_price(feature_df, model_name)
        predicted_today_price = today_pred["predicted_price"]
        last_close = float(feature_df["Close"].iloc[-1])
        closes = feature_df["Close"].values.astype(float)

        # Hitung tanggal dengan offset hari kerja
        last_data_date = feature_df.index[-1]
        today_date = last_data_date + pd.offsets.BDay(1)
        tomorrow_date = last_data_date + pd.offsets.BDay(2)

        # ── Langkah 2: Bangun fitur sintetis untuk "Hari Ini" ─────────────
        available_features = [f for f in FEATURE_COLUMNS if f in feature_df.columns]
        synthetic = feature_df[available_features].iloc[-1].copy().astype(float)

        # Daily return berdasarkan predicted price
        new_daily_return = (
            (predicted_today_price - last_close) / last_close * 100
            if last_close != 0
            else 0.0
        )
        synthetic["daily_return"] = new_daily_return

        # MA 7: 6 close aktual terakhir + predicted_today
        recent_7 = np.append(closes[-6:], predicted_today_price)
        synthetic["ma_7"] = float(np.mean(recent_7))

        # MA 30: 29 close aktual terakhir + predicted_today
        recent_30 = np.append(closes[-29:], predicted_today_price)
        synthetic["ma_30"] = float(np.mean(recent_30))

        # Rolling volatility (7 hari): 6 return aktual + return baru
        recent_returns = feature_df["daily_return"].values.astype(float)
        recent_ret_7 = np.append(recent_returns[-6:], new_daily_return)
        synthetic["rolling_volatility"] = float(np.std(recent_ret_7))

        # Momentum: predicted_today - close 10 hari lalu
        if len(closes) >= 10:
            synthetic["momentum"] = float(predicted_today_price - closes[-10])

        # Harga OHLC sintetis (aproksimasi)
        if "Open" in synthetic.index:
            synthetic["Open"] = last_close
        if "High" in synthetic.index:
            synthetic["High"] = max(last_close, predicted_today_price) * 1.005
        if "Low" in synthetic.index:
            synthetic["Low"] = min(last_close, predicted_today_price) * 0.995

        # Volume: rata-rata 7 hari terakhir
        if "Volume" in synthetic.index and "Volume" in feature_df.columns:
            synthetic["Volume"] = float(feature_df["Volume"].tail(7).mean())

        # sentiment_score: gunakan nilai terakhir yang diketahui
        # (sudah ada di synthetic, tidak perlu override)

        # ── Langkah 3: Prediksi Besok (H+1) ──────────────────────────────
        today_date_ts = pd.Timestamp(today_date)
        synthetic_df = pd.DataFrame(
            [synthetic[available_features].fillna(0)],
            index=pd.DatetimeIndex([today_date_ts]),
        )
        predicted_tomorrow_price = float(
            self.trainer.predict(model_name, synthetic_df)[0]
        )

        change_tomorrow = predicted_tomorrow_price - predicted_today_price
        change_pct_tomorrow = (
            (change_tomorrow / predicted_today_price) * 100
            if predicted_today_price != 0
            else 0.0
        )

        tomorrow_pred = {
            "predicted_price": round(predicted_tomorrow_price, 2),
            "current_price": round(predicted_today_price, 2),
            "change": round(change_tomorrow, 2),
            "change_pct": round(change_pct_tomorrow, 4),
            "direction": "📈 Naik" if change_tomorrow > 0 else "📉 Turun",
            "model_used": model_name,
        }

        def _fmt(d) -> str:
            try:
                return d.strftime("%d %B %Y")
            except Exception:
                return str(d)

        return {
            "today": today_pred,
            "tomorrow": tomorrow_pred,
            "last_data_date": _fmt(last_data_date),
            "today_date": _fmt(today_date),
            "tomorrow_date": _fmt(tomorrow_date),
        }

    def get_prediction_dataframe(
        self, model_name: str = "RandomForest"
    ) -> pd.DataFrame:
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
