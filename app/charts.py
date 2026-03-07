"""
charts.py
=========
Modul pembuatan grafik interaktif menggunakan Plotly
untuk dashboard Streamlit.

Grafik yang tersedia:
- Candlestick chart harga saham
- Moving average overlay
- Volume trading bar chart
- Prediksi vs aktual (line chart)
- Distribusi sentimen (pie/bar chart)
- Feature importance chart
- Heatmap korelasi fitur

Penulis: Skripsi D3 Sistem Informasi
"""

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, List, Dict

import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import PRIMARY_COLOR, SECONDARY_COLOR, SUCCESS_COLOR

# Tema warna konsisten
COLORS = {
    "primary":    "#00d4ff",
    "secondary":  "#ff6b6b",
    "positive":   "#00ff88",
    "negative":   "#ff4444",
    "neutral":    "#ffd700",
    "ma_short":   "#ff9f43",
    "ma_long":    "#a29bfe",
    "volume":     "#74b9ff",
    "prediction": "#fd79a8",
    "actual":     "#00cec9",
}


def plot_candlestick(
    df: pd.DataFrame,
    ticker: str = "STOCK",
    show_ma: bool = True,
) -> go.Figure:
    """
    Buat grafik candlestick dengan overlay moving average.

    Parameters
    ----------
    df      : pd.DataFrame — Data OHLCV dengan kolom ma_7 dan ma_30
    ticker  : str          — Kode ticker untuk judul grafik
    show_ma : bool         — Tampilkan moving average (default: True)

    Returns
    -------
    go.Figure — Objek Plotly figure
    """
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.03,
        row_heights=[0.75, 0.25],
        subplot_titles=(f"{ticker} — Harga Saham", "Volume Trading"),
    )

    # ── Candlestick ──
    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"], high=df["High"],
            low=df["Low"],   close=df["Close"],
            name="OHLC",
            increasing_line_color=COLORS["positive"],
            decreasing_line_color=COLORS["negative"],
        ),
        row=1, col=1,
    )

    # ── Moving Averages ──
    if show_ma and "ma_7" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["ma_7"],
                name="MA 7", line=dict(color=COLORS["ma_short"], width=1.5),
                opacity=0.8,
            ),
            row=1, col=1,
        )

    if show_ma and "ma_30" in df.columns:
        fig.add_trace(
            go.Scatter(
                x=df.index, y=df["ma_30"],
                name="MA 30", line=dict(color=COLORS["ma_long"], width=1.5),
                opacity=0.8,
            ),
            row=1, col=1,
        )

    # ── Volume ──
    colors_vol = [
        COLORS["positive"] if c >= o else COLORS["negative"]
        for c, o in zip(df["Close"], df["Open"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index, y=df["Volume"],
            name="Volume", marker_color=colors_vol, opacity=0.7,
        ),
        row=2, col=1,
    )

    # Layout
    fig.update_layout(
        **_dark_layout(),
        height=500,
        xaxis_rangeslider_visible=False,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_yaxes(title_text="Harga (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


def plot_price_line(
    df: pd.DataFrame,
    ticker: str = "STOCK",
    show_ma: bool = True,
    show_bollinger: bool = False,
) -> go.Figure:
    """
    Buat grafik garis harga dengan indikator teknikal.

    Parameters
    ----------
    df               : pd.DataFrame — Data saham dengan fitur teknikal
    ticker           : str          — Kode ticker
    show_ma          : bool         — Tampilkan moving average
    show_bollinger   : bool         — Tampilkan Bollinger Bands

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    # Harga Close
    fig.add_trace(go.Scatter(
        x=df.index, y=df["Close"],
        name="Harga Close",
        line=dict(color=COLORS["primary"], width=2),
        fill="tozeroy",
        fillcolor="rgba(0, 212, 255, 0.05)",
    ))

    # Moving Averages
    if show_ma:
        if "ma_7" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["ma_7"],
                name="MA 7 Hari",
                line=dict(color=COLORS["ma_short"], width=1.5, dash="dot"),
            ))
        if "ma_30" in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df["ma_30"],
                name="MA 30 Hari",
                line=dict(color=COLORS["ma_long"], width=1.5, dash="dash"),
            ))

    # Bollinger Bands
    if show_bollinger and "bb_upper" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["bb_upper"],
            name="BB Upper", line=dict(color="rgba(255,255,0,0.5)", width=1),
        ))
        fig.add_trace(go.Scatter(
            x=df.index, y=df["bb_lower"],
            name="BB Lower", line=dict(color="rgba(255,255,0,0.5)", width=1),
            fill="tonexty", fillcolor="rgba(255,255,0,0.05)",
        ))

    fig.update_layout(
        **_dark_layout(),
        title=f"{ticker} — Tren Harga & Moving Average",
        yaxis_title="Harga (USD)",
        xaxis_title="Tanggal",
        height=450,
    )
    return fig


def plot_actual_vs_predicted(
    y_true: pd.Series,
    y_pred: np.ndarray,
    model_name: str = "Model",
    ticker: str = "STOCK",
) -> go.Figure:
    """
    Buat grafik perbandingan harga aktual vs hasil prediksi.

    Parameters
    ----------
    y_true     : pd.Series  — Nilai aktual
    y_pred     : np.ndarray — Nilai prediksi
    model_name : str        — Nama model
    ticker     : str        — Kode ticker

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    # Aktual
    fig.add_trace(go.Scatter(
        x=list(range(len(y_true))),
        y=y_true.values if hasattr(y_true, "values") else y_true,
        name="Harga Aktual",
        line=dict(color=COLORS["actual"], width=2),
    ))

    # Prediksi
    fig.add_trace(go.Scatter(
        x=list(range(len(y_pred))),
        y=y_pred,
        name=f"Prediksi ({model_name})",
        line=dict(color=COLORS["prediction"], width=2, dash="dash"),
    ))

    fig.update_layout(
        **_dark_layout(),
        title=f"{ticker} — Aktual vs Prediksi ({model_name})",
        yaxis_title="Harga (USD)",
        xaxis_title="Data Point (Test Set)",
        height=400,
    )
    return fig


def plot_sentiment_distribution(
    news_df: pd.DataFrame,
) -> go.Figure:
    """
    Buat grafik distribusi sentimen berita.

    Parameters
    ----------
    news_df : pd.DataFrame — DataFrame berita dengan kolom 'sentiment_label'

    Returns
    -------
    go.Figure
    """
    if "sentiment_label" not in news_df.columns:
        return go.Figure()

    counts = news_df["sentiment_label"].value_counts()

    fig = go.Figure(data=[
        go.Pie(
            labels=counts.index,
            values=counts.values,
            hole=0.4,
            marker_colors=[
                COLORS["positive"], COLORS["negative"], COLORS["neutral"]
            ][:len(counts)],
        )
    ])

    fig.update_layout(
        **_dark_layout(),
        title="Distribusi Sentimen Berita",
        height=350,
    )
    return fig


def plot_sentiment_timeline(
    daily_sentiment: pd.DataFrame,
) -> go.Figure:
    """
    Buat grafik timeline skor sentimen harian.

    Parameters
    ----------
    daily_sentiment : pd.DataFrame — DataFrame dengan index tanggal dan kolom sentiment_score

    Returns
    -------
    go.Figure
    """
    fig = go.Figure()

    scores = daily_sentiment["sentiment_score"] if "sentiment_score" in daily_sentiment.columns else \
             daily_sentiment.get("avg_sentiment", pd.Series())

    # Warna bar berdasarkan nilai
    colors_bar = [
        COLORS["positive"] if v > 0 else COLORS["negative"]
        for v in scores.values
    ]

    fig.add_trace(go.Bar(
        x=scores.index,
        y=scores.values,
        name="Sentimen Harian",
        marker_color=colors_bar,
        opacity=0.8,
    ))

    # Garis nol
    fig.add_hline(y=0, line_dash="dot", line_color="white", opacity=0.5)

    fig.update_layout(
        **_dark_layout(),
        title="Timeline Sentimen Berita Harian",
        yaxis_title="Skor Sentimen",
        xaxis_title="Tanggal",
        height=300,
    )
    return fig


def plot_feature_importance(
    importance: pd.Series,
    top_n: int = 10,
) -> go.Figure:
    """
    Buat grafik horizontal bar untuk feature importance.

    Parameters
    ----------
    importance : pd.Series — Feature importance (sorted descending)
    top_n      : int       — Tampilkan N fitur teratas

    Returns
    -------
    go.Figure
    """
    top_features = importance.head(top_n).sort_values()

    fig = go.Figure(go.Bar(
        x=top_features.values,
        y=top_features.index,
        orientation="h",
        marker_color=COLORS["primary"],
        marker_line_color="white",
        marker_line_width=0.5,
    ))

    fig.update_layout(
        **_dark_layout(),
        title=f"Top {top_n} Fitur Terpenting (Random Forest)",
        xaxis_title="Importance Score",
        yaxis_title="Fitur",
        height=350,
    )
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> go.Figure:
    """
    Buat heatmap korelasi antar fitur.

    Parameters
    ----------
    df : pd.DataFrame — DataFrame fitur numerik

    Returns
    -------
    go.Figure
    """
    numeric_df = df.select_dtypes(include=[np.number]).dropna()
    corr_matrix = numeric_df.corr()

    fig = go.Figure(data=go.Heatmap(
        z=corr_matrix.values,
        x=corr_matrix.columns,
        y=corr_matrix.index,
        colorscale="RdBu",
        zmid=0,
        text=corr_matrix.round(2).values,
        texttemplate="%{text}",
        textfont={"size": 9},
    ))

    fig.update_layout(
        **_dark_layout(),
        title="Heatmap Korelasi Antar Fitur",
        height=450,
    )
    return fig


def plot_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """
    Buat grafik perbandingan performa model ML.

    Parameters
    ----------
    comparison_df : pd.DataFrame — Tabel perbandingan dari evaluator

    Returns
    -------
    go.Figure
    """
    if comparison_df.empty:
        return go.Figure()

    metrics  = ["MAE", "RMSE", "R² Score"]
    models   = comparison_df["Model"].tolist()

    fig = make_subplots(
        rows=1, cols=3,
        subplot_titles=metrics,
    )

    bar_colors = [COLORS["primary"], COLORS["secondary"], COLORS["ma_long"]]

    for i, metric in enumerate(metrics, 1):
        if metric in comparison_df.columns:
            fig.add_trace(
                go.Bar(
                    x=models,
                    y=comparison_df[metric],
                    name=metric,
                    marker_color=bar_colors[i - 1],
                    showlegend=False,
                ),
                row=1, col=i,
            )

    fig.update_layout(
        **_dark_layout(),
        title="Perbandingan Performa Model Machine Learning",
        height=350,
    )
    return fig


# ─────────────────────────────────────────
# HELPER: DARK THEME LAYOUT
# ─────────────────────────────────────────
def _dark_layout() -> dict:
    """
    Kembalikan konfigurasi layout dasar untuk Plotly.
    """
    return {
        "margin":        {"l": 50, "r": 20, "t": 60, "b": 40},
    }
