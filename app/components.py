"""
components.py
=============
Komponen UI reusable untuk dashboard Streamlit.
Berisi fungsi helper untuk menampilkan card, metrik,
tabel, dan elemen UI lainnya secara konsisten.

Penulis: Skripsi D3 Sistem Informasi
"""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st


def render_metric_card(
    label: str,
    value: str,
    delta: Optional[str] = None,
    delta_color: str = "normal",
    icon: str = "",
) -> None:
    """
    Render kartu metrik dengan label dan nilai.

    Parameters
    ----------
    label       : str — Label metrik
    value       : str — Nilai utama
    delta       : str — Nilai delta/perubahan (opsional)
    delta_color : str — Warna delta ('normal', 'inverse', 'off')
    icon        : str — Emoji ikon
    """
    st.metric(
        label=f"{icon} {label}" if icon else label,
        value=value,
        delta=delta,
        delta_color=delta_color,
    )


def render_stock_header(
    ticker: str,
    company_name: str,
    current_price: float,
    price_change: float,
    price_change_pct: float,
) -> None:
    """
    Render header informasi saham di bagian atas halaman.

    Parameters
    ----------
    ticker           : str   — Kode ticker
    company_name     : str   — Nama perusahaan
    current_price    : float — Harga saat ini
    price_change     : float — Perubahan harga absolut
    price_change_pct : float — Perubahan harga persen
    """
    col1, col2, col3 = st.columns([2, 1, 1])

    with col1:
        st.markdown(f"## {ticker}")
        st.caption(company_name)

    with col2:
        st.markdown(f"### Rp. {current_price:,.2f}")

    with col3:
        color = "🟢" if price_change >= 0 else "🔴"
        sign = "+" if price_change >= 0 else ""
        st.markdown(f"### {color} {sign}{price_change:,.2f}")
        st.caption(f"{sign}{price_change_pct:.2f}%")


def render_model_metrics(eval_result: Dict) -> None:
    """
    Render tabel metrik evaluasi model ML dalam 4 kolom.

    Parameters
    ----------
    eval_result : dict — Hasil evaluasi dari ModelEvaluator.evaluate()
    """
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("MAE", f"{eval_result.get('mae', 0):.4f}")
    with col2:
        st.metric("RMSE", f"{eval_result.get('rmse', 0):.4f}")
    with col3:
        st.metric("R² Score", f"{eval_result.get('r2', 0):.4f}")
    with col4:
        st.metric("MAPE", f"{eval_result.get('mape', 0):.2f}%")


def render_prediction_banner(
    current_price: float,
    predicted_price: float,
    change_pct: float,
    model_name: str,
    label: str = "Prediksi Harga Berikutnya",
    date_label: str = "",
) -> None:
    """
    Render banner prediksi harga dengan warna sesuai arah.

    Parameters
    ----------
    current_price   : float — Harga saat ini / harga acuan
    predicted_price : float — Harga prediksi
    change_pct      : float — Persen perubahan
    model_name      : str   — Nama model yang digunakan
    label           : str   — Judul banner (default: 'Prediksi Harga Berikutnya')
    date_label      : str   — Tanggal prediksi (opsional, tampil di sub-judul)
    """
    is_up = change_pct >= 0
    bg_color = "#1a3a2a" if is_up else "#3a1a1a"
    border = "#00ff88" if is_up else "#ff4444"
    arrow = "📈" if is_up else "📉"
    sign = "+" if is_up else ""
    date_html = (
        f"<span style='margin-left:8px;color:#666;'>({date_label})</span>"
        if date_label
        else ""
    )

    st.markdown(
        f"""
        <div style="
            background: {bg_color};
            border-left: 4px solid {border};
            padding: 16px 20px;
            border-radius: 8px;
            margin: 8px 0;
        ">
            <div style="font-size: 13px; color: #aaa; margin-bottom: 4px;">
                {label} — {model_name}{date_html}
            </div>
            <div style="font-size: 28px; font-weight: bold; color: white;">
                {arrow} Rp. {predicted_price:,.2f}
                <span style="font-size: 16px; color: {border};">
                    ({sign}{change_pct:.2f}%)
                </span>
            </div>
            <div style="font-size: 12px; color: #888; margin-top: 4px;">
                Harga acuan: Rp. {current_price:,.2f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_dual_prediction_banner(
    two_day_result: dict,
) -> None:
    """
    Render dua banner prediksi berdampingan:
      - Kiri  : Prediksi Hari Ini  (H)   — data aktual H-1 → prediksi H
      - Kanan : Prediksi Besok (H+1)     — fitur sintetis H → prediksi H+1

    Parameters
    ----------
    two_day_result : dict — hasil dari StockPredictor.predict_two_days()
        Kunci yang dibutuhkan:
            'today'          : dict prediksi hari ini
            'tomorrow'       : dict prediksi besok
            'last_data_date' : str  tanggal data terakhir (H-1)
            'today_date'     : str  tanggal hari ini (H)
            'tomorrow_date'  : str  tanggal besok (H+1)
    """
    today_pred = two_day_result["today"]
    tomorrow_pred = two_day_result["tomorrow"]
    today_date = two_day_result.get("today_date", "")
    tomorrow_date = two_day_result.get("tomorrow_date", "")
    last_data_date = two_day_result.get("last_data_date", "")

    # Info banner: data terakhir tersedia
    st.markdown(
        f"""
        <div style="
            background: #1a1d24;
            border: 1px solid #2d3139;
            border-radius: 6px;
            padding: 8px 14px;
            margin-bottom: 10px;
            font-size: 12px;
            color: #888;
        ">
            ℹ️ Data terakhir tersedia: <strong style="color:#aaa;">{last_data_date}</strong>
            &nbsp;·&nbsp; Prediksi dihitung 1 dan 2 hari kerja ke depan.
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_today, col_tomorrow = st.columns(2)

    with col_today:
        render_prediction_banner(
            current_price=today_pred["current_price"],
            predicted_price=today_pred["predicted_price"],
            change_pct=today_pred["change_pct"],
            model_name=today_pred["model_used"],
            label="📅 Prediksi Hari Ini",
            date_label=today_date,
        )

    with col_tomorrow:
        render_prediction_banner(
            current_price=tomorrow_pred["current_price"],
            predicted_price=tomorrow_pred["predicted_price"],
            change_pct=tomorrow_pred["change_pct"],
            model_name=tomorrow_pred["model_used"],
            label="🔮 Prediksi Besok (H+1)",
            date_label=tomorrow_date,
        )


def render_news_card(
    title: str,
    source: str,
    published_date: str,
    sentiment_label: str,
    sentiment_score: float,
    url: str = "#",
) -> None:
    """
    Render kartu berita individu dengan informasi sentimen.

    Parameters
    ----------
    title           : str   — Judul berita
    source          : str   — Nama sumber berita
    published_date  : str   — Tanggal publikasi
    sentiment_label : str   — Label sentimen
    sentiment_score : float — Skor sentimen numerik
    url             : str   — URL berita
    """
    # Tentukan warna sentimen
    if sentiment_label == "Positif":
        sent_color = "#00ff88"
        sent_icon = "😊"
    elif sentiment_label == "Negatif":
        sent_color = "#ff4444"
        sent_icon = "😟"
    else:
        sent_color = "#ffd700"
        sent_icon = "😐"

    st.markdown(
        f"""
        <div style="
            background: #1a1d24;
            border: 1px solid #2d3139;
            border-radius: 8px;
            padding: 14px 16px;
            margin: 8px 0;
        ">
            <div style="font-weight: 600; font-size: 14px; color: white; margin-bottom: 6px;">
                <a href="{url}" target="_blank" style="color: white; text-decoration: none;">{title}</a>
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div style="font-size: 12px; color: #888;">
                    📰 {source} &nbsp;|&nbsp; 🗓️ {published_date}
                </div>
                <div style="font-size: 12px; color: {sent_color}; font-weight: 600;">
                    {sent_icon} {sentiment_label} ({sentiment_score:+.3f})
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_info_box(title: str, content: str, box_type: str = "info") -> None:
    """
    Render kotak informasi berwarna.

    Parameters
    ----------
    title    : str — Judul kotak
    content  : str — Isi konten
    box_type : str — Tipe: 'info', 'success', 'warning', 'error'
    """
    colors = {
        "info": ("#00d4ff", "#001a2e"),
        "success": ("#00ff88", "#001a14"),
        "warning": ("#ffd700", "#1a1400"),
        "error": ("#ff4444", "#1a0000"),
    }
    border, bg = colors.get(box_type, colors["info"])

    st.markdown(
        f"""
        <div style="
            background: {bg};
            border-left: 3px solid {border};
            padding: 12px 16px;
            border-radius: 6px;
            margin: 6px 0;
        ">
            <div style="font-weight: 600; color: {border}; margin-bottom: 4px;">{title}</div>
            <div style="color: #ccc; font-size: 13px;">{content}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_feature_table(feature_df: pd.DataFrame, n_rows: int = 10) -> None:
    """
    Render tabel fitur terakhir dengan styling.

    Parameters
    ----------
    feature_df : pd.DataFrame — Dataset fitur
    n_rows     : int          — Jumlah baris yang ditampilkan
    """
    display_cols = [
        col
        for col in [
            "Close",
            "daily_return",
            "ma_7",
            "ma_30",
            "momentum",
            "rsi",
            "sentiment_score",
        ]
        if col in feature_df.columns
    ]

    if not display_cols:
        st.warning("Kolom fitur tidak ditemukan.")
        return

    df_display = feature_df[display_cols].tail(n_rows).copy()
    df_display = df_display.round(4)

    # Rename kolom untuk tampilan
    rename_map = {
        "Close": "Harga Close",
        "daily_return": "Return Harian (%)",
        "ma_7": "MA 7 Hari",
        "ma_30": "MA 30 Hari",
        "momentum": "Momentum",
        "rsi": "RSI",
        "sentiment_score": "Skor Sentimen",
    }
    df_display.rename(columns=rename_map, inplace=True)
    st.dataframe(df_display, use_container_width=True, height=300)


def render_sidebar_info(ticker: str, company_info: Dict) -> None:
    """
    Render informasi perusahaan di sidebar.

    Parameters
    ----------
    ticker       : str  — Kode ticker
    company_info : dict — Informasi perusahaan dari yfinance
    """
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"### 🏢 {company_info.get('name', ticker)}")

    fields = [
        ("Sektor", company_info.get("sector", "N/A")),
        ("Industri", company_info.get("industry", "N/A")),
        ("52W High", f"Rp. {company_info.get('52w_high', 0):,.2f}"),
        ("52W Low", f"Rp. {company_info.get('52w_low', 0):,.2f}"),
        ("P/E Ratio", f"{company_info.get('pe_ratio', 0):.2f}"),
    ]

    for label, value in fields:
        st.sidebar.markdown(
            f"<div style='font-size: 12px;'>"
            f"<span style='color:#888;'>{label}:</span> "
            f"<span style='color:white;'>{value}</span></div>",
            unsafe_allow_html=True,
        )


def render_loading_spinner(message: str = "Memuat data...") -> None:
    """
    Tampilkan pesan loading di tengah halaman.

    Parameters
    ----------
    message : str — Pesan yang ditampilkan
    """
    st.markdown(
        f"""
        <div style="text-align:center; padding: 40px;">
            <div style="font-size: 32px;">⏳</div>
            <div style="color: #aaa; margin-top: 8px;">{message}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
