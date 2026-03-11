"""
ml_advanced.py
==============
Modul tambahan untuk UI Machine Learning Advanced (LSTM & Hybrid Ensemble).
Digunakan oleh streamlit_app.py untuk menampilkan fitur LSTM dan Hybrid.

Fungsi:
- render_lstm_section()     : UI untuk training dan evaluasi LSTM
- render_hybrid_section()   : UI untuk Hybrid Ensemble
- render_advanced_comparison(): Perbandingan 5 model (LinReg, RF, GB, LSTM, Hybrid)

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import LSTM_BATCH_SIZE, LSTM_EPOCHS, LSTM_SEQUENCE_LENGTH

# Try import LSTM dan Hybrid
try:
    from src.lstm_model import LSTMStockPredictor, train_lstm_model
    from src.predictor import HybridPredictor
    from src.train_model import train_lstm_for_ticker

    ADVANCED_AVAILABLE = True
except ImportError as e:
    ADVANCED_AVAILABLE = False
    import_error_msg = str(e)


# ═════════════════════════════════════════════════════════════════
# LSTM SECTION
# ═════════════════════════════════════════════════════════════════
def render_lstm_section(ticker: str, feature_df: pd.DataFrame) -> Optional[Dict]:
    """
    Render section untuk LSTM training dan evaluation.

    Parameters
    ----------
    ticker     : str — Kode ticker saham
    feature_df : pd.DataFrame — Dataset fitur lengkap

    Returns
    -------
    dict — LSTM results atau None jika tidak tersedia
    """
    st.subheader("🧠 LSTM (Long Short-Term Memory)")

    if not ADVANCED_AVAILABLE:
        st.error(
            "⚠️ **LSTM tidak tersedia!**\n\n"
            "TensorFlow belum terinstall. Install dengan:\n\n"
            "```bash\n"
            "pip install tensorflow>=2.13.0\n"
            "```"
        )
        return None

    st.markdown(
        "Model Deep Learning untuk menangkap pola temporal dalam data time series. "
        "LSTM menggunakan sequence 30 hari terakhir untuk memprediksi harga besok."
    )

    # Konfigurasi LSTM
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        seq_len = st.number_input(
            "Sequence Length (hari)",
            min_value=10,
            max_value=60,
            value=LSTM_SEQUENCE_LENGTH,
            help="Panjang window lookback untuk sequence data",
        )
    with col_cfg2:
        epochs = st.number_input(
            "Epochs",
            min_value=10,
            max_value=200,
            value=LSTM_EPOCHS,
            help="Jumlah epoch training",
        )
    with col_cfg3:
        batch_size = st.number_input(
            "Batch Size",
            min_value=8,
            max_value=128,
            value=LSTM_BATCH_SIZE,
            help="Ukuran batch untuk training",
        )

    # Tombol Train LSTM
    train_lstm_btn = st.button("🚀 Latih Model LSTM", key="train_lstm_btn")

    # Check apakah sudah ada hasil LSTM di session
    lstm_results = st.session_state.get("lstm_results")

    if train_lstm_btn or lstm_results is not None:
        if train_lstm_btn or lstm_results is None:
            with st.spinner(
                "⏳ Melatih LSTM... Ini bisa memakan waktu beberapa menit."
            ):
                try:
                    results = train_lstm_for_ticker(
                        feature_df=feature_df,
                        ticker=ticker,
                        sequence_length=seq_len,
                        epochs=epochs,
                        batch_size=batch_size,
                        test_split=0.2,
                    )

                    if results is not None:
                        st.session_state.lstm_results = results
                        lstm_results = results
                        st.success("✅ LSTM berhasil dilatih!")
                    else:
                        st.error("❌ LSTM training gagal.")
                        return None

                except Exception as e:
                    st.error(f"Error saat training LSTM: {e}")
                    return None

        # Tampilkan hasil LSTM
        if lstm_results is not None:
            metrics = lstm_results["metrics"]

            # Metrik
            st.markdown("#### 📊 Metrik Evaluasi LSTM")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("MAE (Test)", f"{metrics['test_mae']:.4f}")
            with col2:
                st.metric("RMSE (Test)", f"{metrics['test_rmse']:.4f}")
            with col3:
                st.metric("R² Score (Test)", f"{metrics['test_r2']:.4f}")
            with col4:
                mape = (
                    metrics.get("test_mape")
                    if "test_mape" in metrics
                    else (metrics["test_mae"] / np.mean(metrics["y_test"]) * 100)
                )
                st.metric("MAPE", f"{mape:.2f}%")

            # Plot training history
            st.markdown("#### 📈 Training History")
            lstm_model = lstm_results["lstm_model"]
            if lstm_model.history is not None:
                fig = plot_lstm_training_history(lstm_model.history)
                st.plotly_chart(fig, use_container_width=True)

            # Plot actual vs predicted
            st.markdown("#### 🎯 Prediksi vs Aktual (Test Set)")
            y_test = metrics["y_test"]
            y_pred = metrics["y_pred"]
            fig_pred = plot_lstm_predictions(y_test, y_pred, ticker)
            st.plotly_chart(fig_pred, use_container_width=True)

            return lstm_results

    return None


def plot_lstm_training_history(history: Dict) -> go.Figure:
    """
    Plot training history LSTM (loss & val_loss).

    Parameters
    ----------
    history : dict — History dari training (loss, val_loss, dll)

    Returns
    -------
    go.Figure — Plotly figure
    """
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Loss (MSE)", "MAE"),
        horizontal_spacing=0.12,
    )

    # Plot Loss
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(history["loss"]) + 1)),
            y=history["loss"],
            name="Train Loss",
            line=dict(color="#00d4ff", width=2),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(history["val_loss"]) + 1)),
            y=history["val_loss"],
            name="Val Loss",
            line=dict(color="#ff6b6b", width=2),
        ),
        row=1,
        col=1,
    )

    # Plot MAE
    if "mae" in history:
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(history["mae"]) + 1)),
                y=history["mae"],
                name="Train MAE",
                line=dict(color="#00d4ff", width=2),
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(history["val_mae"]) + 1)),
                y=history["val_mae"],
                name="Val MAE",
                line=dict(color="#ff6b6b", width=2),
            ),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Loss (MSE)", row=1, col=1)
    fig.update_yaxes(title_text="MAE", row=1, col=2)

    fig.update_layout(
        height=400,
        showlegend=True,
        template="plotly_dark",
        title_text="LSTM Training History",
        title_font_size=16,
    )

    return fig


def plot_lstm_predictions(
    y_test: np.ndarray, y_pred: np.ndarray, ticker: str
) -> go.Figure:
    """
    Plot actual vs predicted untuk LSTM.

    Parameters
    ----------
    y_test : np.ndarray — Nilai aktual
    y_pred : np.ndarray — Nilai prediksi
    ticker : str — Ticker saham

    Returns
    -------
    go.Figure — Plotly figure
    """
    fig = go.Figure()

    # Actual
    fig.add_trace(
        go.Scatter(
            x=list(range(len(y_test))),
            y=y_test,
            name="Aktual",
            line=dict(color="#00ff88", width=2),
            mode="lines",
        )
    )

    # Predicted
    fig.add_trace(
        go.Scatter(
            x=list(range(len(y_pred))),
            y=y_pred,
            name="Prediksi LSTM",
            line=dict(color="#00d4ff", width=2, dash="dash"),
            mode="lines",
        )
    )

    fig.update_layout(
        title=f"LSTM Predictions — {ticker}",
        xaxis_title="Index (Test Set)",
        yaxis_title="Harga (Rp)",
        height=400,
        template="plotly_dark",
        hovermode="x unified",
    )

    return fig


# ═════════════════════════════════════════════════════════════════
# HYBRID ENSEMBLE SECTION
# ═════════════════════════════════════════════════════════════════
def render_hybrid_section(
    ticker: str,
    feature_df: pd.DataFrame,
    ml_results: Dict,
    lstm_results: Optional[Dict],
) -> Optional[Dict]:
    """
    Render section untuk Hybrid Ensemble Predictor.

    Parameters
    ----------
    ticker       : str — Kode ticker saham
    feature_df   : pd.DataFrame — Dataset fitur lengkap
    ml_results   : dict — Hasil training ML models (LinReg, RF, GB)
    lstm_results : dict — Hasil training LSTM (opsional)

    Returns
    -------
    dict — Hybrid results atau None
    """
    st.subheader("🔮 Hybrid Ensemble Predictor")

    if not ADVANCED_AVAILABLE:
        st.warning(
            "⚠️ Hybrid Ensemble memerlukan TensorFlow. Install dengan: `pip install tensorflow`"
        )
        return None

    st.markdown(
        "**Hybrid Ensemble** menggabungkan prediksi dari 4 model dengan weighted average:\n"
        "- 🧠 LSTM (40%) — Temporal pattern\n"
        "- 🌲 Gradient Boosting (30%) — Non-linear ML\n"
        "- 🌳 Random Forest (20%) — Robust ensemble\n"
        "- 📈 Linear Regression (10%) — Baseline stabilizer"
    )

    # Check apakah semua model tersedia
    models_available = []
    if ml_results is not None:
        models_available.extend(
            ["LinearRegression", "RandomForest", "GradientBoosting"]
        )
    if lstm_results is not None:
        models_available.append("LSTM")

    if len(models_available) < 2:
        st.warning(
            "⚠️ Hybrid Ensemble memerlukan minimal 2 model. Latih model terlebih dahulu."
        )
        return None

    st.info(f"✅ Model tersedia: {', '.join(models_available)}")

    # Mode bobot
    weight_mode = st.radio(
        "Mode Bobot",
        ["Manual (Default)", "Auto-Tune (Inverse MAE)"],
        help="Manual: gunakan bobot default dari config. Auto: hitung bobot berdasarkan performa.",
    )

    # Tombol evaluate hybrid
    eval_hybrid_btn = st.button("🔮 Evaluasi Hybrid Ensemble", key="eval_hybrid_btn")

    hybrid_results = st.session_state.get("hybrid_results")

    if eval_hybrid_btn or hybrid_results is not None:
        if eval_hybrid_btn or hybrid_results is None:
            with st.spinner("⏳ Mengevaluasi Hybrid Ensemble..."):
                try:
                    # Inisialisasi HybridPredictor
                    hybrid = HybridPredictor(
                        ticker=ticker,
                        weight_mode="auto" if "Auto" in weight_mode else "manual",
                    )

                    # Load models
                    hybrid.load_models()

                    # Ambil test data dari ml_results
                    X_test = ml_results["X_test"]
                    y_test = ml_results["y_test"].values

                    # Evaluate
                    metrics = hybrid.evaluate_hybrid(X_test, y_test, feature_df)

                    # Auto-tune weights jika dipilih
                    if "Auto" in weight_mode:
                        # Kumpulkan prediksi individual
                        individual_preds = {}
                        for model_name in [
                            "LinearRegression",
                            "RandomForest",
                            "GradientBoosting",
                        ]:
                            if model_name in ml_results["predictions"]:
                                individual_preds[model_name] = ml_results[
                                    "predictions"
                                ][model_name]

                        if lstm_results is not None:
                            individual_preds["LSTM"] = lstm_results["metrics"]["y_pred"]

                        # Auto-tune
                        hybrid.auto_tune_weights(y_test, individual_preds)

                    # Simpan results
                    hybrid_results = {
                        "hybrid_predictor": hybrid,
                        "metrics": metrics,
                        "weights": hybrid.get_weights(),
                    }
                    st.session_state.hybrid_results = hybrid_results
                    st.success("✅ Hybrid Ensemble berhasil dievaluasi!")

                except Exception as e:
                    st.error(f"Error saat evaluasi Hybrid: {e}")
                    return None

        # Tampilkan hasil
        if hybrid_results is not None:
            metrics = hybrid_results["metrics"]
            weights = hybrid_results["weights"]

            # Metrik Hybrid
            st.markdown("#### 📊 Metrik Hybrid Ensemble")
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("MAE", f"{metrics['mae']:.4f}")
            with col2:
                st.metric("RMSE", f"{metrics['rmse']:.4f}")
            with col3:
                st.metric("R² Score", f"{metrics['r2']:.4f}")
            with col4:
                st.metric("MAPE", f"{metrics['mape']:.2f}%")

            # Bobot yang digunakan
            st.markdown("#### ⚖️ Bobot Model")
            weight_df = pd.DataFrame(
                {"Model": list(weights.keys()), "Bobot": list(weights.values())}
            )
            fig_weights = go.Figure(
                data=[
                    go.Pie(
                        labels=weight_df["Model"],
                        values=weight_df["Bobot"],
                        hole=0.3,
                        marker=dict(
                            colors=["#00d4ff", "#ff6b6b", "#00ff88", "#ffd700"]
                        ),
                    )
                ]
            )
            fig_weights.update_layout(
                title="Distribusi Bobot Hybrid Ensemble",
                height=400,
                template="plotly_dark",
            )
            st.plotly_chart(fig_weights, use_container_width=True)

            # Actual vs Predicted
            st.markdown("#### 🎯 Hybrid Predictions vs Aktual")
            y_test = metrics["y_test"]
            y_pred = metrics["y_pred"]
            fig_pred = plot_hybrid_predictions(y_test, y_pred, ticker)
            st.plotly_chart(fig_pred, use_container_width=True)

            return hybrid_results

    return None


def plot_hybrid_predictions(
    y_test: np.ndarray, y_pred: np.ndarray, ticker: str
) -> go.Figure:
    """Plot actual vs predicted untuk Hybrid Ensemble."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=list(range(len(y_test))),
            y=y_test,
            name="Aktual",
            line=dict(color="#00ff88", width=2),
            mode="lines",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=list(range(len(y_pred))),
            y=y_pred,
            name="Prediksi Hybrid",
            line=dict(color="#ffd700", width=2, dash="dash"),
            mode="lines",
        )
    )

    fig.update_layout(
        title=f"Hybrid Ensemble Predictions — {ticker}",
        xaxis_title="Index (Test Set)",
        yaxis_title="Harga (Rp)",
        height=400,
        template="plotly_dark",
        hovermode="x unified",
    )

    return fig


# ═════════════════════════════════════════════════════════════════
# PERBANDINGAN SEMUA MODEL (5 MODEL)
# ═════════════════════════════════════════════════════════════════
def render_advanced_comparison(
    ml_results: Dict, lstm_results: Optional[Dict], hybrid_results: Optional[Dict]
) -> None:
    """
    Render tabel dan chart perbandingan 5 model:
    Linear Regression, Random Forest, Gradient Boosting, LSTM, Hybrid.

    Parameters
    ----------
    ml_results     : dict — Hasil ML tradisional
    lstm_results   : dict — Hasil LSTM (opsional)
    hybrid_results : dict — Hasil Hybrid (opsional)
    """
    st.markdown("---")
    st.subheader("🏆 Perbandingan Semua Model (ML + LSTM + Hybrid)")

    # Buat comparison table
    comparison_data = []

    # ML models
    if ml_results is not None and "comparison_table" in ml_results:
        comp_df = ml_results["comparison_table"]
        for _, row in comp_df.iterrows():
            comparison_data.append(
                {
                    "Model": row["Model"],
                    "MAE": row["MAE"],
                    "RMSE": row["RMSE"],
                    "R² Score": row["R² Score"],
                    "MAPE (%)": row.get("MAPE (%)", 0),
                }
            )

    # LSTM
    if lstm_results is not None:
        metrics = lstm_results["metrics"]
        mape = metrics.get("test_mape", 0)
        if mape == 0:
            mape = (metrics["test_mae"] / np.mean(metrics["y_test"])) * 100
        comparison_data.append(
            {
                "Model": "LSTM",
                "MAE": metrics["test_mae"],
                "RMSE": metrics["test_rmse"],
                "R² Score": metrics["test_r2"],
                "MAPE (%)": mape,
            }
        )

    # Hybrid
    if hybrid_results is not None:
        metrics = hybrid_results["metrics"]
        comparison_data.append(
            {
                "Model": "Hybrid Ensemble",
                "MAE": metrics["mae"],
                "RMSE": metrics["rmse"],
                "R² Score": metrics["r2"],
                "MAPE (%)": metrics["mape"],
            }
        )

    if not comparison_data:
        st.warning("Tidak ada model yang tersedia untuk dibandingkan.")
        return

    # Buat DataFrame
    comparison_df = pd.DataFrame(comparison_data)

    # Tampilkan tabel
    st.dataframe(
        comparison_df.style.highlight_max(subset=["R² Score"], color="#1a3a2a")
        .highlight_min(subset=["MAE", "RMSE", "MAPE (%)"], color="#1a3a2a")
        .format(
            {
                "MAE": "{:.4f}",
                "RMSE": "{:.4f}",
                "R² Score": "{:.4f}",
                "MAPE (%)": "{:.2f}",
            }
        ),
        use_container_width=True,
    )

    # Chart perbandingan
    st.markdown("#### 📊 Visualisasi Perbandingan")

    # Subplot: MAE dan R²
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("MAE (Lower is Better)", "R² Score (Higher is Better)"),
        horizontal_spacing=0.15,
    )

    # MAE
    fig.add_trace(
        go.Bar(
            x=comparison_df["Model"],
            y=comparison_df["MAE"],
            name="MAE",
            marker=dict(color="#ff6b6b"),
            text=comparison_df["MAE"].round(4),
            textposition="outside",
        ),
        row=1,
        col=1,
    )

    # R²
    fig.add_trace(
        go.Bar(
            x=comparison_df["Model"],
            y=comparison_df["R² Score"],
            name="R² Score",
            marker=dict(color="#00ff88"),
            text=comparison_df["R² Score"].round(4),
            textposition="outside",
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(tickangle=-45, row=1, col=1)
    fig.update_xaxes(tickangle=-45, row=1, col=2)
    fig.update_yaxes(title_text="MAE", row=1, col=1)
    fig.update_yaxes(title_text="R² Score", row=1, col=2)

    fig.update_layout(
        height=500,
        showlegend=False,
        template="plotly_dark",
        title_text="Model Comparison",
    )

    st.plotly_chart(fig, use_container_width=True)

    # Tampilkan winner
    best_r2_model = comparison_df.loc[comparison_df["R² Score"].idxmax(), "Model"]
    best_mae_model = comparison_df.loc[comparison_df["MAE"].idxmin(), "Model"]

    st.success(
        f"🏆 **Best Model (R² Score):** {best_r2_model}  \n"
        f"🎯 **Best Model (MAE):** {best_mae_model}"
    )


# ═════════════════════════════════════════════════════════════════
# PREDIKSI MENGGUNAKAN HYBRID
# ═════════════════════════════════════════════════════════════════
def render_hybrid_prediction(ticker: str, feature_df: pd.DataFrame) -> None:
    """
    Render prediksi harga berikutnya menggunakan Hybrid Ensemble.

    Parameters
    ----------
    ticker     : str — Ticker saham
    feature_df : pd.DataFrame — Dataset fitur
    """
    st.markdown("---")
    st.subheader("🔮 Prediksi Hybrid — Harga Besok")

    hybrid_results = st.session_state.get("hybrid_results")
    if hybrid_results is None:
        st.info("💡 Evaluasi Hybrid Ensemble terlebih dahulu untuk melihat prediksi.")
        return

    try:
        hybrid_predictor = hybrid_results["hybrid_predictor"]
        pred_result = hybrid_predictor.predict_next_price_hybrid(feature_df)

        # Banner prediksi
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 💰 Harga Saat Ini")
            st.markdown(f"## Rp. {pred_result['current_price']:,.2f}")

        with col2:
            st.markdown("#### 🔮 Prediksi Besok (Hybrid)")
            change_color = "green" if pred_result["change"] > 0 else "red"
            st.markdown(
                f"## <span style='color:{change_color}'>Rp. {pred_result['hybrid_prediction']:,.2f}</span>",
                unsafe_allow_html=True,
            )
            st.markdown(
                f"{pred_result['direction']} {pred_result['change']:+,.2f} ({pred_result['change_pct']:+.2f}%)"
            )

        # Breakdown kontribusi
        st.markdown("#### 📊 Kontribusi Per Model")
        contrib = pred_result["contributions"]
        weights = pred_result["weights_used"]

        contrib_df = pd.DataFrame(
            {
                "Model": list(contrib.keys()),
                "Prediksi": [
                    pred_result["individual_predictions"][m] for m in contrib.keys()
                ],
                "Bobot": [weights[m] for m in contrib.keys()],
                "Kontribusi": list(contrib.values()),
            }
        )

        st.dataframe(
            contrib_df.style.format(
                {
                    "Prediksi": "Rp. {:.2f}",
                    "Bobot": "{:.4f}",
                    "Kontribusi": "Rp. {:.2f}",
                }
            ),
            use_container_width=True,
        )

    except Exception as e:
        st.error(f"Error saat prediksi: {e}")
