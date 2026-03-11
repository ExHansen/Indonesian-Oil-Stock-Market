"""
lstm_model.py
=============
Modul LSTM (Long Short-Term Memory) untuk prediksi harga saham.
Menggabungkan data teknikal dan sentimen berita dalam sequence temporal.

Arsitektur:
- LSTM Layer 1: 64 units, return_sequences=True + Dropout 0.2
- LSTM Layer 2: 32 units, return_sequences=False + Dropout 0.2
- Dense Layer: 16 units, ReLU activation
- Output Layer: 1 unit (prediksi harga Close H+1)

Input:
- Fitur teknikal: OHLCV + indikator (MA, EMA, MACD, RSI, Bollinger, dll)
- Fitur sentimen NLP: sentiment_score, news_count, kategori sentimen

Penulis: Skripsi D3 Sistem Informasi
Topik  : Hybrid Ensemble LSTM + ML untuk Prediksi Saham
"""

import os
import sys
import warnings
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import MODELS_DIR
from utils.helpers import ensure_dir, setup_logger

logger = setup_logger(__name__)

# ─────────────────────────────────────────────────────────
# TRY IMPORT TENSORFLOW (FALLBACK JIKA TIDAK TERSEDIA)
# ─────────────────────────────────────────────────────────
try:
    import tensorflow as tf
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow import keras
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.optimizers import Adam

    TF_AVAILABLE = True
    logger.info(f"✓ TensorFlow versi {tf.__version__} berhasil dimuat.")
except ImportError as e:
    TF_AVAILABLE = False
    logger.warning(
        f"TensorFlow tidak tersedia: {e}\n"
        "LSTM tidak dapat dijalankan. Install dengan: pip install tensorflow"
    )


class LSTMStockPredictor:
    """
    Kelas untuk prediksi harga saham menggunakan LSTM.

    Attributes
    ----------
    ticker           : str — Kode ticker saham
    sequence_length  : int — Panjang sequence lookback (default: 30 hari)
    model            : keras.Model — Model LSTM yang sudah dikompilasi
    scaler           : MinMaxScaler — Scaler untuk normalisasi data
    feature_columns  : List[str] — Daftar nama fitur yang digunakan
    history          : dict — History training (loss, val_loss per epoch)
    """

    def __init__(
        self,
        ticker: str = "MEDC.JK",
        sequence_length: int = 30,
        epochs: int = 50,
        batch_size: int = 32,
    ):
        """
        Inisialisasi LSTMStockPredictor.

        Parameters
        ----------
        ticker          : str — Kode ticker saham
        sequence_length : int — Panjang window sequence (default: 30 hari)
        epochs          : int — Jumlah epoch training (default: 50)
        batch_size      : int — Ukuran batch training (default: 32)
        """
        if not TF_AVAILABLE:
            raise ImportError(
                "TensorFlow tidak tersedia. Install dengan:\n"
                "pip install tensorflow>=2.13.0"
            )

        self.ticker = ticker.upper()
        self.sequence_length = sequence_length
        self.epochs = epochs
        self.batch_size = batch_size

        self.model: Optional[keras.Model] = None
        self.scaler: Optional[MinMaxScaler] = None
        self.feature_columns: List[str] = []
        self.history: Optional[Dict] = None

        self.n_features = 0

        logger.info(
            f"LSTM Predictor diinisialisasi — Ticker: {self.ticker}, "
            f"Sequence Length: {sequence_length}, Epochs: {epochs}"
        )

    # ═════════════════════════════════════════════════════════════
    # 1. ARSITEKTUR MODEL
    # ═════════════════════════════════════════════════════════════
    def build_model(self, n_features: int) -> keras.Model:
        """
        Bangun arsitektur model LSTM.

        Arsitektur:
        - Input: (sequence_length, n_features)
        - LSTM 1: 64 units, return_sequences=True
        - Dropout 1: 0.2
        - LSTM 2: 32 units, return_sequences=False
        - Dropout 2: 0.2
        - Dense: 16 units, ReLU
        - Output: 1 unit (harga prediksi)

        Parameters
        ----------
        n_features : int — Jumlah fitur input

        Returns
        -------
        keras.Model — Model LSTM yang sudah dikompilasi
        """
        logger.info(f"Membangun arsitektur LSTM dengan {n_features} fitur ...")

        model = Sequential(name=f"LSTM_{self.ticker}")

        # Layer 1: LSTM dengan 64 units
        model.add(
            LSTM(
                units=64,
                return_sequences=True,
                input_shape=(self.sequence_length, n_features),
                name="lstm_layer_1",
            )
        )
        model.add(Dropout(0.2, name="dropout_1"))

        # Layer 2: LSTM dengan 32 units
        model.add(LSTM(units=32, return_sequences=False, name="lstm_layer_2"))
        model.add(Dropout(0.2, name="dropout_2"))

        # Layer 3: Dense layer
        model.add(Dense(16, activation="relu", name="dense_layer"))

        # Output Layer: Prediksi harga (1 nilai)
        model.add(Dense(1, activation="linear", name="output"))

        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=0.001), loss="mse", metrics=["mae", "mape"]
        )

        self.model = model
        self.n_features = n_features

        logger.info("✓ Model LSTM berhasil dibangun.")
        logger.info(f"\n{model.summary()}")

        return model

    # ═════════════════════════════════════════════════════════════
    # 2. PERSIAPAN DATA SEQUENCE
    # ═════════════════════════════════════════════════════════════
    def prepare_sequences(
        self,
        df: pd.DataFrame,
        target_column: str = "Close",
    ) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """
        Siapkan data sequence 3D untuk LSTM dari DataFrame.

        Langkah:
        1. Ekstrak fitur teknikal + sentimen
        2. Normalisasi dengan MinMaxScaler
        3. Buat sliding window sequence (lookback = sequence_length)
        4. Target: harga Close pada hari ke-(sequence_length + 1)

        Parameters
        ----------
        df            : pd.DataFrame — Dataset dengan fitur lengkap
        target_column : str — Kolom target (default: "Close")

        Returns
        -------
        Tuple — (X_sequences, y_targets, feature_columns)
            X_sequences: np.ndarray shape (samples, sequence_length, n_features)
            y_targets: np.ndarray shape (samples,)
            feature_columns: List[str] — Nama fitur yang digunakan
        """
        logger.info("Menyiapkan data sequence untuk LSTM ...")

        # ── Step 1: Pilih fitur yang relevan ──────────────────────
        # Fitur teknikal dasar
        technical_features = [
            "Open",
            "High",
            "Low",
            "Close",
            "Volume",
            "daily_return",
            "ma_7",
            "ma_30",
            "ema_12",
            "ema_26",
            "macd",
            "macd_signal",
            "rsi",
            "bb_upper",
            "bb_lower",
            "bb_width",
            "rolling_volatility",
            "momentum",
            "volume_ma_7",
            "volume_change",
            "price_gap",
            "price_gap_pct",
        ]

        # Fitur sentimen NLP
        sentiment_features = [
            "sentiment_score",
            "news_count",
        ]

        # Fitur sentimen kategori (jika tersedia)
        optional_sentiment = [
            "sentiment_weighted",
            "komoditas_score",
            "emiten_score",
            "kebijakan_score",
            "makro_score",
            "geopolitik_score",
            "pos_count",
            "neg_count",
        ]

        # Gabungkan semua fitur
        all_features = technical_features + sentiment_features + optional_sentiment

        # Filter hanya fitur yang ada di DataFrame
        available_features = [f for f in all_features if f in df.columns]

        if len(available_features) == 0:
            raise ValueError("Tidak ada fitur yang tersedia di DataFrame!")

        self.feature_columns = available_features
        logger.info(
            f"Fitur yang digunakan ({len(available_features)}): {available_features}"
        )

        # ── Step 2: Handle missing values ─────────────────────────
        # Forward fill untuk continuity, lalu isi sisa dengan 0 (netral)
        df_filled = df[available_features].copy()
        df_filled = df_filled.fillna(method="ffill").fillna(0)

        target_data = df[target_column].fillna(method="ffill").values

        # ── Step 3: Normalisasi data dengan MinMaxScaler ─────────
        self.scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = self.scaler.fit_transform(df_filled.values)

        logger.info(f"Data dinormalisasi: shape {scaled_data.shape}")

        # ── Step 4: Buat sliding window sequences ────────────────
        X_sequences = []
        y_targets = []

        for i in range(self.sequence_length, len(scaled_data)):
            # Sequence: dari (i - sequence_length) sampai (i - 1)
            X_sequences.append(scaled_data[i - self.sequence_length : i])

            # Target: harga Close pada index i
            y_targets.append(target_data[i])

        X_sequences = np.array(X_sequences)
        y_targets = np.array(y_targets)

        logger.info(
            f"✓ Sequences berhasil dibuat — "
            f"X: {X_sequences.shape}, y: {y_targets.shape}"
        )

        return X_sequences, y_targets, available_features

    # ═════════════════════════════════════════════════════════════
    # 3. TRAINING MODEL
    # ═════════════════════════════════════════════════════════════
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        validation_split: float = 0.2,
        verbose: int = 1,
    ) -> Dict:
        """
        Latih model LSTM dengan data sequence.

        Parameters
        ----------
        X_train          : np.ndarray — Sequence fitur (samples, seq_len, features)
        y_train          : np.ndarray — Target harga (samples,)
        validation_split : float — Proporsi data validasi (default: 0.2)
        verbose          : int — Verbosity level (0=silent, 1=progress bar, 2=one line per epoch)

        Returns
        -------
        dict — Training history (loss, val_loss, mae, val_mae per epoch)
        """
        if self.model is None:
            logger.warning("Model belum dibangun, membangun model otomatis ...")
            self.build_model(n_features=X_train.shape[2])

        logger.info(
            f"Memulai training LSTM — Epochs: {self.epochs}, Batch: {self.batch_size}"
        )

        # Callbacks untuk optimasi training
        callbacks = [
            # Early stopping: berhenti jika val_loss tidak turun selama 10 epoch
            EarlyStopping(
                monitor="val_loss", patience=10, restore_best_weights=True, verbose=1
            ),
            # Reduce learning rate jika val_loss plateau
            ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=5, min_lr=1e-7, verbose=1
            ),
        ]

        # Training
        history = self.model.fit(
            X_train,
            y_train,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            verbose=verbose,
        )

        self.history = history.history

        logger.info(
            f"✓ Training selesai — "
            f"Final Loss: {history.history['loss'][-1]:.4f}, "
            f"Val Loss: {history.history['val_loss'][-1]:.4f}"
        )

        return self.history

    # ═════════════════════════════════════════════════════════════
    # 4. PREDIKSI
    # ═════════════════════════════════════════════════════════════
    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Lakukan prediksi menggunakan model LSTM.

        Parameters
        ----------
        X_test : np.ndarray — Sequence fitur (samples, seq_len, features)

        Returns
        -------
        np.ndarray — Array prediksi harga (samples,)
        """
        if self.model is None:
            raise RuntimeError("Model belum dilatih atau dimuat!")

        predictions = self.model.predict(X_test, verbose=0)
        return predictions.flatten()

    def predict_next(self, df: pd.DataFrame, n_steps: int = 1) -> List[float]:
        """
        Prediksi n hari ke depan dengan pendekatan rolling.

        CATATAN: Untuk prediksi multi-step, kita gunakan pendekatan iteratif
        dimana prediksi hari ini menjadi input untuk prediksi besok.

        Parameters
        ----------
        df      : pd.DataFrame — Dataset terkini (minimal sequence_length baris)
        n_steps : int — Jumlah hari ke depan yang ingin diprediksi

        Returns
        -------
        List[float] — List prediksi harga untuk n hari ke depan
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model atau scaler belum tersedia!")

        # Ambil sequence_length baris terakhir
        if len(df) < self.sequence_length:
            raise ValueError(
                f"DataFrame terlalu pendek. Minimal {self.sequence_length} baris."
            )

        # Ekstrak fitur
        df_filled = df[self.feature_columns].copy()
        df_filled = df_filled.fillna(method="ffill").fillna(0)

        # Normalisasi
        scaled_data = self.scaler.transform(df_filled.values)

        # Ambil window terakhir
        current_sequence = scaled_data[-self.sequence_length :]

        predictions = []

        for step in range(n_steps):
            # Reshape untuk batch prediction: (1, sequence_length, n_features)
            X_input = current_sequence.reshape(1, self.sequence_length, self.n_features)

            # Prediksi
            pred = self.model.predict(X_input, verbose=0)[0, 0]
            predictions.append(pred)

            # Update sequence: geser 1 step, tambahkan prediksi baru
            # (Untuk simplifikasi, kita copy fitur terakhir dan update hanya Close)
            new_row = current_sequence[-1].copy()
            # Asumsikan Close ada di feature_columns
            if "Close" in self.feature_columns:
                close_idx = self.feature_columns.index("Close")
                new_row[close_idx] = pred  # Update dengan prediksi (sudah scaled)

            # Shift sequence
            current_sequence = np.vstack([current_sequence[1:], new_row])

        # Denormalisasi prediksi (hanya kolom Close)
        # Karena MinMaxScaler punya banyak fitur, kita perlu inverse hanya untuk Close
        # Workaround: buat array dummy dengan shape yang sama
        if "Close" in self.feature_columns:
            close_idx = self.feature_columns.index("Close")
            dummy = np.zeros((len(predictions), len(self.feature_columns)))
            dummy[:, close_idx] = predictions
            predictions_denorm = self.scaler.inverse_transform(dummy)[:, close_idx]
        else:
            predictions_denorm = predictions

        return predictions_denorm.tolist()

    # ═════════════════════════════════════════════════════════════
    # 5. SIMPAN & MUAT MODEL
    # ═════════════════════════════════════════════════════════════
    def save_model(self, custom_path: Optional[str] = None) -> Dict[str, str]:
        """
        Simpan model LSTM dan scaler ke disk.

        Model disimpan dalam format .keras (TensorFlow native).
        Scaler disimpan dengan joblib (.pkl).

        Parameters
        ----------
        custom_path : str — Path custom (opsional)

        Returns
        -------
        dict — {'model_path': ..., 'scaler_path': ...}
        """
        if self.model is None or self.scaler is None:
            raise RuntimeError("Model atau scaler belum tersedia untuk disimpan!")

        ensure_dir(MODELS_DIR)

        # Path untuk model dan scaler
        if custom_path:
            model_path = custom_path
        else:
            model_path = os.path.join(MODELS_DIR, f"{self.ticker}_LSTM_model.keras")

        scaler_path = os.path.join(MODELS_DIR, f"{self.ticker}_LSTM_scaler.pkl")
        metadata_path = os.path.join(MODELS_DIR, f"{self.ticker}_LSTM_metadata.pkl")

        # Simpan model
        self.model.save(model_path)
        logger.info(f"✓ Model LSTM disimpan: {model_path}")

        # Simpan scaler
        joblib.dump(self.scaler, scaler_path)
        logger.info(f"✓ Scaler disimpan: {scaler_path}")

        # Simpan metadata
        metadata = {
            "ticker": self.ticker,
            "sequence_length": self.sequence_length,
            "n_features": self.n_features,
            "feature_columns": self.feature_columns,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
        }
        joblib.dump(metadata, metadata_path)
        logger.info(f"✓ Metadata disimpan: {metadata_path}")

        return {
            "model_path": model_path,
            "scaler_path": scaler_path,
            "metadata_path": metadata_path,
        }

    def load_model(self, ticker: Optional[str] = None) -> None:
        """
        Muat model LSTM dan scaler dari disk.

        Parameters
        ----------
        ticker : str — Kode ticker (opsional, default: self.ticker)
        """
        ticker = ticker or self.ticker

        model_path = os.path.join(MODELS_DIR, f"{ticker}_LSTM_model.keras")
        scaler_path = os.path.join(MODELS_DIR, f"{ticker}_LSTM_scaler.pkl")
        metadata_path = os.path.join(MODELS_DIR, f"{ticker}_LSTM_metadata.pkl")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model tidak ditemukan: {model_path}")

        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler tidak ditemukan: {scaler_path}")

        # Muat model
        self.model = keras.models.load_model(model_path)
        logger.info(f"✓ Model LSTM dimuat: {model_path}")

        # Muat scaler
        self.scaler = joblib.load(scaler_path)
        logger.info(f"✓ Scaler dimuat: {scaler_path}")

        # Muat metadata jika ada
        if os.path.exists(metadata_path):
            metadata = joblib.load(metadata_path)
            self.sequence_length = metadata.get("sequence_length", 30)
            self.n_features = metadata.get("n_features", 0)
            self.feature_columns = metadata.get("feature_columns", [])
            logger.info(f"✓ Metadata dimuat: {metadata}")

    # ═════════════════════════════════════════════════════════════
    # 6. UTILITAS
    # ═════════════════════════════════════════════════════════════
    def get_model_summary(self) -> str:
        """Kembalikan summary model sebagai string."""
        if self.model is None:
            return "Model belum dibangun."

        from io import StringIO

        stream = StringIO()
        self.model.summary(print_fn=lambda x: stream.write(x + "\n"))
        return stream.getvalue()

    def plot_training_history(self):
        """
        Plot training history (loss & val_loss).

        Returns
        -------
        matplotlib.figure.Figure — Figure training history
        """
        if self.history is None:
            logger.warning("Tidak ada history training untuk diplot.")
            return None

        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(14, 5))

            # Plot 1: Loss
            axes[0].plot(self.history["loss"], label="Train Loss", linewidth=2)
            axes[0].plot(self.history["val_loss"], label="Val Loss", linewidth=2)
            axes[0].set_title(
                f"LSTM Training Loss — {self.ticker}", fontsize=14, fontweight="bold"
            )
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Loss (MSE)")
            axes[0].legend()
            axes[0].grid(alpha=0.3)

            # Plot 2: MAE
            if "mae" in self.history:
                axes[1].plot(self.history["mae"], label="Train MAE", linewidth=2)
                axes[1].plot(self.history["val_mae"], label="Val MAE", linewidth=2)
                axes[1].set_title(
                    f"LSTM MAE — {self.ticker}", fontsize=14, fontweight="bold"
                )
                axes[1].set_xlabel("Epoch")
                axes[1].set_ylabel("MAE")
                axes[1].legend()
                axes[1].grid(alpha=0.3)

            plt.tight_layout()
            return fig

        except ImportError:
            logger.warning("Matplotlib tidak tersedia untuk plotting.")
            return None


# ═════════════════════════════════════════════════════════════════
# HELPER FUNCTION: TRAIN LSTM DARI DATAFRAME
# ═════════════════════════════════════════════════════════════════
def train_lstm_model(
    df: pd.DataFrame,
    ticker: str = "MEDC.JK",
    sequence_length: int = 30,
    epochs: int = 50,
    batch_size: int = 32,
    test_split: float = 0.2,
) -> Tuple[LSTMStockPredictor, Dict]:
    """
    Helper function untuk melatih LSTM secara end-to-end.

    Parameters
    ----------
    df              : pd.DataFrame — Dataset dengan fitur lengkap
    ticker          : str — Kode ticker
    sequence_length : int — Panjang sequence lookback
    epochs          : int — Jumlah epoch training
    batch_size      : int — Batch size
    test_split      : float — Proporsi data test

    Returns
    -------
    Tuple — (lstm_predictor, evaluation_metrics)
    """
    if not TF_AVAILABLE:
        raise ImportError(
            "TensorFlow tidak tersedia. Install dengan: pip install tensorflow"
        )

    logger.info("═" * 60)
    logger.info(f"MEMULAI TRAINING LSTM — {ticker}")
    logger.info("═" * 60)

    # Inisialisasi LSTM predictor
    lstm = LSTMStockPredictor(
        ticker=ticker,
        sequence_length=sequence_length,
        epochs=epochs,
        batch_size=batch_size,
    )

    # Siapkan sequences
    X, y, feature_cols = lstm.prepare_sequences(df, target_column="Close")

    # Split train/test (time-based split)
    split_idx = int(len(X) * (1 - test_split))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    # Build model
    lstm.build_model(n_features=X.shape[2])

    # Train
    history = lstm.train(X_train, y_train, validation_split=0.2, verbose=1)

    # Evaluate
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_pred_train = lstm.predict(X_train)
    y_pred_test = lstm.predict(X_test)

    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    train_r2 = r2_score(y_train, y_pred_train)

    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_r2 = r2_score(y_test, y_pred_test)

    metrics = {
        "train_mae": train_mae,
        "train_rmse": train_rmse,
        "train_r2": train_r2,
        "test_mae": test_mae,
        "test_rmse": test_rmse,
        "test_r2": test_r2,
        "y_test": y_test,
        "y_pred": y_pred_test,
    }

    logger.info("═" * 60)
    logger.info("EVALUASI LSTM")
    logger.info("═" * 60)
    logger.info(f"Train MAE  : {train_mae:.4f}")
    logger.info(f"Train RMSE : {train_rmse:.4f}")
    logger.info(f"Train R²   : {train_r2:.4f}")
    logger.info(f"Test MAE   : {test_mae:.4f}")
    logger.info(f"Test RMSE  : {test_rmse:.4f}")
    logger.info(f"Test R²    : {test_r2:.4f}")
    logger.info("═" * 60)

    # Simpan model
    lstm.save_model()

    return lstm, metrics


# ═════════════════════════════════════════════════════════════════
# ENTRYPOINT TESTING
# ═════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    # Test dengan data dummy
    if TF_AVAILABLE:
        logger.info("Testing LSTM Model ...")

        # Buat data dummy
        dates = pd.date_range(start="2020-01-01", periods=300, freq="D")
        np.random.seed(42)

        n_samples = 300
        df_test = pd.DataFrame(
            {
                "Close": 100 + np.cumsum(np.random.randn(n_samples) * 2),
                "Open": 100 + np.cumsum(np.random.randn(n_samples) * 2),
                "High": 102 + np.cumsum(np.random.randn(n_samples) * 2),
                "Low": 98 + np.cumsum(np.random.randn(n_samples) * 2),
                "Volume": np.random.randint(1000000, 5000000, n_samples),
                "daily_return": np.random.randn(n_samples),
                "ma_7": 100 + np.cumsum(np.random.randn(n_samples) * 1.5),
                "ma_30": 100 + np.cumsum(np.random.randn(n_samples) * 1),
                "ema_12": 100 + np.cumsum(np.random.randn(n_samples) * 1.5),
                "ema_26": 100 + np.cumsum(np.random.randn(n_samples) * 1),
                "macd": np.random.randn(n_samples) * 2,
                "macd_signal": np.random.randn(n_samples) * 1.5,
                "rsi": np.random.uniform(30, 70, n_samples),
                "bb_upper": 105 + np.cumsum(np.random.randn(n_samples) * 2),
                "bb_lower": 95 + np.cumsum(np.random.randn(n_samples) * 2),
                "bb_width": np.random.uniform(0.01, 0.05, n_samples),
                "rolling_volatility": np.random.uniform(0.5, 2.5, n_samples),
                "momentum": np.random.randn(n_samples) * 5,
                "volume_ma_7": np.random.randint(1000000, 4000000, n_samples),
                "volume_change": np.random.randn(n_samples) * 10,
                "price_gap": np.random.uniform(0.5, 3, n_samples),
                "price_gap_pct": np.random.uniform(0.5, 3, n_samples),
                "sentiment_score": np.random.uniform(-0.3, 0.3, n_samples),
                "news_count": np.random.randint(0, 10, n_samples),
            },
            index=dates,
        )

        # Train LSTM
        lstm, metrics = train_lstm_model(
            df_test,
            ticker="TEST",
            sequence_length=30,
            epochs=5,  # Sedikit epoch untuk testing
            batch_size=16,
            test_split=0.2,
        )

        logger.info("✓ Testing selesai!")
        logger.info(f"Test MAE: {metrics['test_mae']:.4f}")
        logger.info(f"Test R²: {metrics['test_r2']:.4f}")

    else:
        logger.error("TensorFlow tidak tersedia. Testing dibatalkan.")
