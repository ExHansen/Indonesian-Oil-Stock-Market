"""
predictor.py
============
Modul prediksi harga saham menggunakan model yang sudah dilatih.
Menyatukan pipeline lengkap: load data → feature engineering → prediksi.

Includes:
- StockPredictor: End-to-end prediction pipeline
- HybridPredictor: Ensemble LSTM + ML models dengan weighted average

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.evaluate_model import ModelEvaluator
from src.train_model import ModelTrainer
from utils.config import (
    DATA_DIR,
    FEATURE_COLUMNS,
    HYBRID_WEIGHT_MODE,
    HYBRID_WEIGHTS,
    MODELS_DIR,
    TARGET_COLUMN,
)
from utils.helpers import setup_logger

logger = setup_logger(__name__)

# Try import LSTM (optional)
try:
    from src.lstm_model import LSTMStockPredictor

    LSTM_AVAILABLE = True
except ImportError:
    LSTM_AVAILABLE = False
    logger.warning("LSTM tidak tersedia. TensorFlow belum terinstall.")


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


# ═════════════════════════════════════════════════════════════════
# HYBRID ENSEMBLE PREDICTOR
# ═════════════════════════════════════════════════════════════════
class HybridPredictor:
    """
    Hybrid Ensemble Predictor — Menggabungkan prediksi dari:
    - LSTM (Deep Learning, temporal pattern)
    - Gradient Boosting (Non-linear ML)
    - Random Forest (Robust ensemble)
    - Linear Regression (Baseline)

    Metode: Weighted Average
    Bobot dapat di-set manual atau auto-tuned berdasarkan inverse MAE.

    Attributes
    ----------
    ticker         : str — Kode ticker saham
    models         : dict — Dictionary model yang sudah dilatih
    lstm_model     : LSTMStockPredictor — Model LSTM
    weights        : dict — Bobot untuk weighted average
    weight_mode    : str — "manual" atau "auto"
    """

    def __init__(
        self,
        ticker: str = "MEDC.JK",
        weights: Optional[Dict[str, float]] = None,
        weight_mode: str = HYBRID_WEIGHT_MODE,
    ):
        """
        Inisialisasi HybridPredictor.

        Parameters
        ----------
        ticker      : str — Kode ticker saham
        weights     : dict — Custom weights (opsional, default: HYBRID_WEIGHTS dari config)
        weight_mode : str — "manual" atau "auto"
        """
        self.ticker = ticker.upper()
        self.models: Dict = {}
        self.lstm_model: Optional[LSTMStockPredictor] = None
        self.weights = weights or HYBRID_WEIGHTS.copy()
        self.weight_mode = weight_mode
        self.model_metrics: Dict = {}

        logger.info(f"HybridPredictor diinisialisasi — Ticker: {self.ticker}")

    # ─────────────────────────────────────────────────────────────
    # LOAD MODELS
    # ─────────────────────────────────────────────────────────────
    def load_models(self) -> None:
        """
        Muat semua model yang tersedia untuk ticker ini.

        Model ML (sklearn) dimuat dari .pkl
        Model LSTM dimuat dari .keras
        """
        logger.info(f"Memuat model untuk {self.ticker} ...")

        # Load ML models (sklearn)
        for model_name in ["LinearRegression", "RandomForest", "GradientBoosting"]:
            try:
                model = ModelTrainer.load_model(self.ticker, model_name)
                self.models[model_name] = model
                logger.info(f"✓ {model_name} dimuat.")
            except FileNotFoundError:
                logger.warning(f"Model {model_name} tidak ditemukan.")

        # Load LSTM model
        if LSTM_AVAILABLE:
            try:
                lstm = LSTMStockPredictor(ticker=self.ticker)
                lstm.load_model(self.ticker)
                self.lstm_model = lstm
                self.models["LSTM"] = lstm
                logger.info(f"✓ LSTM dimuat.")
            except FileNotFoundError:
                logger.warning(f"Model LSTM tidak ditemukan untuk {self.ticker}.")
        else:
            logger.warning("LSTM tidak tersedia (TensorFlow tidak terinstall).")

        logger.info(f"Total model dimuat: {len(self.models)}")

    # ─────────────────────────────────────────────────────────────
    # AUTO-TUNE WEIGHTS
    # ─────────────────────────────────────────────────────────────
    def auto_tune_weights(
        self, y_true: np.ndarray, predictions: Dict[str, np.ndarray]
    ) -> Dict[str, float]:
        """
        Hitung bobot optimal berdasarkan inverse MAE.

        Model dengan MAE lebih kecil mendapat bobot lebih besar.

        Parameters
        ----------
        y_true      : np.ndarray — Nilai aktual
        predictions : dict — {model_name: y_pred_array}

        Returns
        -------
        dict — {model_name: weight}
        """
        from sklearn.metrics import mean_absolute_error

        logger.info("Auto-tuning bobot berdasarkan MAE ...")

        mae_scores = {}
        for model_name, y_pred in predictions.items():
            mae = mean_absolute_error(y_true, y_pred)
            mae_scores[model_name] = mae
            logger.info(f"  {model_name}: MAE = {mae:.4f}")

        # Inverse MAE (model bagus = MAE kecil = bobot besar)
        inverse_mae = {name: 1.0 / mae for name, mae in mae_scores.items()}
        total_inverse = sum(inverse_mae.values())

        # Normalisasi agar total = 1.0
        weights = {name: inv / total_inverse for name, inv in inverse_mae.items()}

        logger.info("Bobot hasil auto-tuning:")
        for name, weight in weights.items():
            logger.info(f"  {name}: {weight:.4f}")

        self.weights = weights
        self.weight_mode = "auto"
        return weights

    # ─────────────────────────────────────────────────────────────
    # PREDICT HYBRID
    # ─────────────────────────────────────────────────────────────
    def predict_hybrid(
        self, X: pd.DataFrame, feature_df: Optional[pd.DataFrame] = None
    ) -> Dict:
        """
        Prediksi menggunakan hybrid ensemble.

        Parameters
        ----------
        X          : pd.DataFrame — Fitur untuk ML models (tabular)
        feature_df : pd.DataFrame — Full dataset untuk LSTM (dengan sequence)

        Returns
        -------
        dict — {
            'hybrid_prediction': float,
            'individual_predictions': dict,
            'contributions': dict (bobot × prediksi),
            'weights_used': dict,
        }
        """
        if not self.models:
            raise RuntimeError(
                "Model belum dimuat. Panggil load_models() terlebih dahulu."
            )

        individual_predictions = {}
        available_models = []

        # Prediksi ML models (sklearn)
        for model_name in ["LinearRegression", "RandomForest", "GradientBoosting"]:
            if model_name in self.models:
                model = self.models[model_name]
                X_filled = X.fillna(0)
                pred = float(model.predict(X_filled)[0])
                individual_predictions[model_name] = pred
                available_models.append(model_name)

        # Prediksi LSTM
        if "LSTM" in self.models and feature_df is not None:
            try:
                lstm_pred = self.lstm_model.predict_next(feature_df, n_steps=1)[0]
                individual_predictions["LSTM"] = float(lstm_pred)
                available_models.append("LSTM")
            except Exception as e:
                logger.warning(f"LSTM prediction gagal: {e}")

        if not individual_predictions:
            raise RuntimeError("Tidak ada model yang berhasil melakukan prediksi!")

        # Filter bobot hanya untuk model yang tersedia
        active_weights = {
            name: self.weights.get(name, 0)
            for name in available_models
            if name in self.weights
        }

        # Normalisasi bobot agar total = 1.0
        total_weight = sum(active_weights.values())
        if total_weight == 0:
            # Fallback: bobot sama rata
            active_weights = {
                name: 1.0 / len(available_models) for name in available_models
            }
            total_weight = 1.0

        normalized_weights = {
            name: w / total_weight for name, w in active_weights.items()
        }

        # Hitung weighted average
        hybrid_pred = sum(
            individual_predictions[name] * normalized_weights.get(name, 0)
            for name in available_models
        )

        # Hitung kontribusi masing-masing model
        contributions = {
            name: individual_predictions[name] * normalized_weights.get(name, 0)
            for name in available_models
        }

        return {
            "hybrid_prediction": round(hybrid_pred, 2),
            "individual_predictions": {
                k: round(v, 2) for k, v in individual_predictions.items()
            },
            "contributions": {k: round(v, 2) for k, v in contributions.items()},
            "weights_used": {k: round(v, 4) for k, v in normalized_weights.items()},
            "available_models": available_models,
        }

    def predict_next_price_hybrid(self, feature_df: pd.DataFrame) -> Dict:
        """
        Prediksi harga berikutnya menggunakan hybrid ensemble.

        Parameters
        ----------
        feature_df : pd.DataFrame — Dataset fitur terkini

        Returns
        -------
        dict — Hasil prediksi hybrid lengkap dengan breakdown
        """
        # Ambil fitur untuk ML models
        available_features = [f for f in FEATURE_COLUMNS if f in feature_df.columns]
        last_row = feature_df[available_features].iloc[[-1]]

        # Prediksi hybrid
        result = self.predict_hybrid(X=last_row, feature_df=feature_df)

        # Tambahkan info harga saat ini
        current_price = float(feature_df["Close"].iloc[-1])
        predicted_price = result["hybrid_prediction"]
        change = predicted_price - current_price
        change_pct = (change / current_price) * 100 if current_price != 0 else 0

        result.update(
            {
                "current_price": round(current_price, 2),
                "change": round(change, 2),
                "change_pct": round(change_pct, 4),
                "direction": "📈 Naik" if change > 0 else "📉 Turun",
            }
        )

        return result

    # ─────────────────────────────────────────────────────────────
    # EVALUATE HYBRID
    # ─────────────────────────────────────────────────────────────
    def evaluate_hybrid(
        self, X_test: pd.DataFrame, y_test: np.ndarray, feature_df: pd.DataFrame
    ) -> Dict:
        """
        Evaluasi performa hybrid ensemble pada test set.

        Parameters
        ----------
        X_test     : pd.DataFrame — Fitur test set (tabular)
        y_test     : np.ndarray — Target aktual
        feature_df : pd.DataFrame — Full dataset untuk LSTM

        Returns
        -------
        dict — Metrik evaluasi (MAE, RMSE, R², MAPE)
        """
        from sklearn.metrics import (
            mean_absolute_error,
            mean_absolute_percentage_error,
            mean_squared_error,
            r2_score,
        )

        logger.info("Evaluasi Hybrid Ensemble pada test set ...")

        # Collect all predictions
        all_predictions = {name: [] for name in self.models.keys()}
        hybrid_predictions = []

        for i in range(len(X_test)):
            # Prediksi per row
            X_single = X_test.iloc[[i]]

            individual_preds = {}

            # ML models
            for model_name in ["LinearRegression", "RandomForest", "GradientBoosting"]:
                if model_name in self.models:
                    pred = float(self.models[model_name].predict(X_single.fillna(0))[0])
                    individual_preds[model_name] = pred
                    all_predictions[model_name].append(pred)

            # LSTM (gunakan sequence dari feature_df)
            if "LSTM" in self.models:
                try:
                    # Ambil sequence sampai index i
                    test_start_idx = len(feature_df) - len(X_test)
                    current_idx = test_start_idx + i
                    lstm_pred = self.lstm_model.predict_next(
                        feature_df.iloc[: current_idx + 1], n_steps=1
                    )[0]
                    individual_preds["LSTM"] = float(lstm_pred)
                    all_predictions["LSTM"].append(lstm_pred)
                except Exception as e:
                    logger.warning(f"LSTM prediction error at index {i}: {e}")

            # Weighted average
            active_weights = {
                name: self.weights.get(name, 0)
                for name in individual_preds.keys()
                if name in self.weights
            }
            total_w = sum(active_weights.values()) or 1.0
            normalized_w = {name: w / total_w for name, w in active_weights.items()}

            hybrid_pred = sum(
                individual_preds[name] * normalized_w.get(name, 0)
                for name in individual_preds.keys()
            )
            hybrid_predictions.append(hybrid_pred)

        hybrid_predictions = np.array(hybrid_predictions)

        # Hitung metrik
        mae = mean_absolute_error(y_test, hybrid_predictions)
        rmse = np.sqrt(mean_squared_error(y_test, hybrid_predictions))
        r2 = r2_score(y_test, hybrid_predictions)
        mape = mean_absolute_percentage_error(y_test, hybrid_predictions) * 100

        metrics = {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "mape": mape,
            "y_test": y_test,
            "y_pred": hybrid_predictions,
        }

        # Juga evaluasi model individual untuk comparison
        for model_name, preds in all_predictions.items():
            if len(preds) == len(y_test):
                preds_array = np.array(preds)
                metrics[f"{model_name}_mae"] = mean_absolute_error(y_test, preds_array)
                metrics[f"{model_name}_r2"] = r2_score(y_test, preds_array)

        logger.info(f"Hybrid Ensemble Metrics:")
        logger.info(f"  MAE  : {mae:.4f}")
        logger.info(f"  RMSE : {rmse:.4f}")
        logger.info(f"  R²   : {r2:.4f}")
        logger.info(f"  MAPE : {mape:.2f}%")

        return metrics

    # ─────────────────────────────────────────────────────────────
    # GETTERS
    # ─────────────────────────────────────────────────────────────
    def get_weights(self) -> Dict[str, float]:
        """Kembalikan bobot saat ini."""
        return self.weights

    def set_weights(self, weights: Dict[str, float]) -> None:
        """
        Set bobot manual.

        Parameters
        ----------
        weights : dict — {model_name: weight}
        """
        # Validasi total bobot = 1.0
        total = sum(weights.values())
        if not np.isclose(total, 1.0):
            logger.warning(
                f"Total bobot {total:.4f} ≠ 1.0. Akan dinormalisasi otomatis."
            )
            weights = {name: w / total for name, w in weights.items()}

        self.weights = weights
        self.weight_mode = "manual"
        logger.info(f"Bobot diupdate: {weights}")
