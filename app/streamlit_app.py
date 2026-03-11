"""
streamlit_app.py
================
Dashboard utama sistem analisis dan prediksi harga saham
berbasis AI untuk sektor Oil & Gas.

Halaman:
1. 🏠 Dashboard Overview  — Ringkasan dan pilihan ticker
2. 📊 Visualisasi Saham   — Grafik harga, MA, volume
3. 🤖 Machine Learning    — Prediksi dan evaluasi model
4. 📰 Berita & Sentimen   — Berita terkini + analisis sentimen
5. 🧠 AI Analysis         — Analisis otomatis Gemini AI

Cara menjalankan:
    streamlit run app/streamlit_app.py

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys
import warnings
from datetime import datetime

import numpy as np
import pandas as pd

"""
streamlit_app.py
================
Dashboard utama untuk sistem prediksi saham AI (Enhanced News & Summary).
"""
import streamlit as st
from dotenv import load_dotenv

# Muat environment variables dari file .env dengan override
load_dotenv(override=True)

warnings.filterwarnings("ignore")

# Tambahkan root proyek ke sys.path
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from ai.ai_engine import StockAIAnalyzerEngine
from app.charts import (
    plot_actual_vs_predicted,
    plot_candlestick,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_model_comparison,
    plot_price_line,
    plot_sentiment_distribution,
    plot_sentiment_timeline,
)
from app.components import (
    render_dual_prediction_banner,
    render_feature_table,
    render_info_box,
    render_metric_card,
    render_model_metrics,
    render_news_card,
    render_prediction_banner,
    render_sidebar_info,
    render_stock_header,
)
from src.feature_engineering import FeatureEngineer
from src.news_fetcher import NewsFetcher, generate_sample_news
from src.predictor import StockPredictor
from src.sentiment_analysis import SentimentAnalyzer
from src.stock_data_loader import StockDataLoader
from utils.config import (
    DASHBOARD_ICON,
    DASHBOARD_TITLE,
    DEFAULT_TICKER,
    MA_LONG_WINDOW,
    MA_SHORT_WINDOW,
    STOCK_TICKERS,
)
from utils.helpers import format_number, format_percentage, get_trend_direction

# ─────────────────────────────────────────────────────────
# KONFIGURASI HALAMAN
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title=DASHBOARD_TITLE,
    page_icon=DASHBOARD_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS kustom untuk tampilan profesional yang responsif terhadap tema
st.markdown(
    """
<style>
    /* Kartu metrik */
    [data-testid="metric-container"] {
        background: var(--secondary-background-color);
        border: 1px solid var(--faded-text-color);
        border-radius: 8px;
        padding: 16px;
    }

    /* Tombol */
    .stButton > button {
        background: linear-gradient(90deg, #00d4ff, #0099cc);
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        padding: 8px 20px;
    }

    /* Divider */
    hr { border-color: var(--faded-text-color); }

    /* Tab aktif */
    .stTabs [aria-selected="true"] {
        color: #00d4ff !important;
        border-bottom-color: #00d4ff !important;
    }

    /* Badge */
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        font-size: 11px;
        font-weight: 600;
        color: white;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────
# SESSION STATE INITIALIZATION
# ─────────────────────────────────────────────────────────
if "stock_data" not in st.session_state:
    st.session_state.stock_data = None
if "feature_df" not in st.session_state:
    st.session_state.feature_df = None
if "news_df" not in st.session_state:
    st.session_state.news_df = None
if "daily_sentiment" not in st.session_state:
    st.session_state.daily_sentiment = None
if "pred_results" not in st.session_state:
    st.session_state.pred_results = None
if "predictor" not in st.session_state:
    st.session_state.predictor = None
if "company_info" not in st.session_state:
    st.session_state.company_info = {}
if "current_ticker" not in st.session_state:
    st.session_state.current_ticker = DEFAULT_TICKER
if "data_loaded" not in st.session_state:
    st.session_state.data_loaded = False


# ─────────────────────────────────────────────────────────
# FUNGSI HELPER CACHE
# ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False, ttl=3600)
def load_stock(ticker: str) -> tuple:
    # Buat loader dengan end_date otomatis hari ini
    loader = StockDataLoader(ticker, end_date=datetime.now().strftime("%Y-%m-%d"))

    # Ambil data. Jika user baru saja klik "Clear Cache",
    # Streamlit akan menjalankan fungsi ini lagi.
    data = loader.fetch(use_cache=True)

    info = loader.get_company_info()
    stats = loader.get_statistics()
    return data, info, stats


@st.cache_data(show_spinner=False, ttl=1800)
def load_news(ticker: str) -> tuple:
    """
    Load dan analisis berita (cached 30 menit per ticker).
    Otomatis mencari berita yang relevan berdasarkan ticker yang dipilih.
    """
    from utils.config import GNEWS_API_KEY, get_news_queries_for_ticker

    fetcher = NewsFetcher()

    # Selalu ambil berita terbaru (abaikan cache CSV internal),
    # tapi tetap di-cache oleh Streamlit lewat @st.cache_data.
    if GNEWS_API_KEY and GNEWS_API_KEY != "your_gnews_api_key_here":
        # Gunakan query yang relevan untuk ticker ini
        queries = get_news_queries_for_ticker(ticker)
        with st.spinner(
            f"🔍 Mencari berita (7 hari terakhir) untuk {ticker} ({len(queries)} query + global geopolitik)..."
        ):
            # Ambil berita 7 hari terakhir lalu batasi 50 teratas
            df_news = fetcher.fetch_all_queries(queries=queries, days_back=7)
            if (
                df_news is not None
                and not df_news.empty
                and "published_at" in df_news.columns
            ):
                df_news = df_news.sort_values("published_at", ascending=False).head(50)
    else:
        df_news = generate_sample_news(60)

    if df_news is None or df_news.empty:
        return pd.DataFrame(), pd.DataFrame()

    # Analisis sentimen
    analyzer = SentimentAnalyzer()
    df_news = analyzer.analyze_dataframe(df_news)

    # Tambahkan dummy kolom jika tidak ada
    if "sentiment_score" not in df_news.columns:
        df_news["sentiment_score"] = 0.0
    daily_sent = analyzer.get_daily_sentiment(df_news)
    return df_news, daily_sent


@st.cache_data(show_spinner=False)
def build_features(
    ticker: str, _stock_df: pd.DataFrame, _daily_sentiment: pd.DataFrame
) -> pd.DataFrame:
    """Build feature engineering dataset (cached)."""
    engineer = FeatureEngineer(_stock_df, _daily_sentiment)
    return engineer.build_features()


# ─────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────
def render_sidebar() -> str:
    """Render sidebar dan kembalikan ticker yang dipilih."""
    with st.sidebar:
        st.markdown(f"# {DASHBOARD_ICON} Stock AI")
        st.markdown("**Sistem Prediksi Saham Oil & Gas**")
        st.markdown("---")

        # Pilih ticker
        ticker_options = list(STOCK_TICKERS.keys())
        ticker_labels = [f"{k} — {v}" for k, v in STOCK_TICKERS.items()]
        selected_idx = ticker_options.index(st.session_state.current_ticker)

        selected_label = st.selectbox(
            "🏢 Pilih Saham",
            options=ticker_labels,
            index=selected_idx,
        )
        ticker = selected_label.split(" — ")[0]

        # Tombol load data
        st.markdown("---")
        if st.button("🔄 Load / Refresh Data", use_container_width=True):
            # 1. Bersihkan cache Streamlit
            st.cache_data.clear()
            st.session_state.data_loaded = False
            st.session_state.pred_results = None
            st.rerun()

        # Info perusahaan
        if st.session_state.company_info:
            render_sidebar_info(ticker, st.session_state.company_info)

        # Konfigurasi
        st.sidebar.markdown("### ⚙️ Pengaturan")

        # Pilihan Engine AI
        ai_engine_options = ["Groq (Llama-3)", "Google Gemini (Flash)"]
        # Gunakan nilai di session_state sebagai sumber kebenaran,
        # default pertama kali: Groq supaya konsisten dengan tampilan.
        current_engine = st.session_state.get("ai_engine", "groq")
        default_index = 0 if current_engine == "groq" else 1

        selected_engine = st.sidebar.selectbox(
            "Model AI (Generative)",
            options=ai_engine_options,
            index=default_index,
            help="Pilih otak AI yang akan memberikan laporan analisis harian.",
        )

        # Simpan kembali pilihan user dalam bentuk kode mesin yang konsisten
        st.session_state["ai_engine"] = (
            "groq" if "Groq" in selected_engine else "gemini"
        )

        use_sentiment = st.sidebar.checkbox(
            "Gunakan Custom ML (Sentimen Indo)",
            value=True,
            help="Gabungkan prediksi harga teknikal dengan Machine Learning teks berita lokal berbahasa Indonesia.",
        )
        show_ma = st.sidebar.checkbox("Tampilkan Moving Average", value=True)
        st.session_state["use_sentiment"] = use_sentiment
        st.session_state["show_ma"] = show_ma

        # Status API
        st.sidebar.markdown("---")
        st.sidebar.markdown("### 🔌 Status API")

        # Gemini Status
        gemini_key = os.getenv("GEMINI_API_KEY", "")
        if gemini_key and gemini_key not in ["", "your_gemini_api_key_here"]:
            st.sidebar.success("✅ Gemini: Aktif")
        else:
            st.sidebar.warning("😟 Gemini: Off")

        # Groq Status
        groq_key = os.getenv("GROQ_API_KEY", "")
        if groq_key and groq_key not in ["", "your_groq_api_key_here"]:
            st.sidebar.success("✅ Groq: Aktif")
        else:
            st.sidebar.info("💡 Groq: Off")

        # Footer
        st.markdown("---")
        st.markdown(
            "<div style='font-size:11px;color:#555;text-align:center;'>"
            "Hansen Vernandez<br>"
            "Skripsi D3 Sistem Informasi<br>"
            "AI Stock Analysis — Oil & Gas<br>"
            "© 2026</div>",
            unsafe_allow_html=True,
        )
    return ticker


# ─────────────────────────────────────────────────────────
# HALAMAN 1: DASHBOARD OVERVIEW
# ─────────────────────────────────────────────────────────
def page_overview(
    ticker: str, stock_df: pd.DataFrame, stats: dict, company_info: dict
) -> None:
    """Render halaman Dashboard Overview."""
    last_date_obj = stock_df.index[-1]
    date_stock = last_date_obj.strftime("%d %B %Y")

    st.title(f"📊 Dashboard Overview — {ticker}")
    st.markdown(
        f"**{company_info.get('name', ticker)}** | Sektor: {company_info.get('sector', 'Oil & Gas')} | **Tanggal Data: {date_stock}**"
    )
    st.markdown("---")

    # Header harga
    current = stats.get("price_current", 0)
    prev = stock_df["Close"].iloc[-2] if len(stock_df) > 1 else current
    change = current - prev
    pct = (change / prev * 100) if prev != 0 else 0
    render_stock_header(ticker, company_info.get("name", ticker), current, change, pct)

    st.markdown("---")

    # Metrik statistik utama
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("💰 Harga Saat Ini", f"Rp.{current:,.2f}", f"{pct:+.2f}%")
    with c2:
        st.metric("📈 Harga Max", f"Rp.{stats['price_max']:,.2f}")
    with c3:
        st.metric("📉 Harga Min", f"Rp.{stats['price_min']:,.2f}")
    with c4:
        st.metric("📊 Return Tahunan", f"{stats['annual_return']:+.2f}%")
    with c5:
        st.metric("🔥 Volatilitas", f"{stats['annual_vol']:.2f}%")

    st.markdown("---")

    # Grafik ringkasan
    col_l, col_r = st.columns([3, 1])
    with col_l:
        st.subheader("📈 Harga Historis")
        feature_df = st.session_state.feature_df
        if feature_df is not None:
            recent = feature_df.tail(252)  # 1 tahun terakhir
            fig = plot_price_line(recent, ticker, show_ma=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            recent = stock_df.tail(252)
            fig = plot_price_line(recent, ticker, show_ma=False)
            st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("📋 Statistik")
        stat_data = {
            "Rata-rata": f"Rp. {stats['price_mean']:,.2f}",
            "Median": f"Rp. {stats['price_median']:,.2f}",
            "Std Dev": f"Rp. {stats['price_std']:,.2f}",
            "Data Mulai": stats["date_start"],
            "Data Akhir": stats["date_end"],
            "Total Baris": f"{stats['total_records']:,}",
        }
        for key, val in stat_data.items():
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:4px 0;border-bottom:1px solid var(--faded-text-color);'>"
                f"<span style='color:var(--faded-text-color);font-size:13px;'>{key}</span>"
                f"<span style='color:inherit;font-size:13px;'>{val}</span>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Data tabel terbaru
    st.markdown("---")
    st.subheader("🗃️ Data Terbaru")
    display_df = stock_df[["Open", "High", "Low", "Close", "Volume"]].tail(10).copy()
    display_df["Volume"] = display_df["Volume"].apply(lambda x: f"{x:,.0f}")
    st.dataframe(
        display_df.style.format(
            {
                "Open": "Rp. {:.2f}",
                "High": "Rp. {:.2f}",
                "Low": "Rp. {:.2f}",
                "Close": "Rp. {:.2f}",
            }
        ),
        use_container_width=True,
        height=280,
    )


# ─────────────────────────────────────────────────────────
# HALAMAN 2: VISUALISASI SAHAM
# ─────────────────────────────────────────────────────────
def page_visualisasi(
    ticker: str, stock_df: pd.DataFrame, feature_df: pd.DataFrame
) -> None:
    """Render halaman Visualisasi Saham."""
    st.title(f"📊 Visualisasi Saham — {ticker}")
    st.markdown("---")

    # Filter rentang waktu
    col_f1, col_f2 = st.columns([1, 3])
    with col_f1:
        period = st.selectbox(
            "Rentang Waktu",
            ["1 Bulan", "3 Bulan", "6 Bulan", "1 Tahun", "5 Tahun", "Semua"],
        )
    period_map = {
        "1 Bulan": 21,
        "3 Bulan": 63,
        "6 Bulan": 126,
        "1 Tahun": 252,
        "5 Tahun": 1260,
        "Semua": len(stock_df),
    }
    n_days = period_map[period]

    df_plot = (
        feature_df.tail(n_days) if feature_df is not None else stock_df.tail(n_days)
    )

    # Tab grafik
    tab1, tab2, tab3 = st.tabs(["🕯️ Candlestick", "📈 Line Chart", "📉 Indikator"])

    with tab1:
        st.subheader("Grafik Candlestick")
        show_ma_cs = st.session_state.get("show_ma", True)
        fig_cs = plot_candlestick(df_plot, ticker, show_ma=show_ma_cs)
        st.plotly_chart(fig_cs, use_container_width=True)

    with tab2:
        st.subheader("Grafik Harga & Moving Average")
        show_bb = st.checkbox("Tampilkan Bollinger Bands", value=False)
        fig_lc = plot_price_line(df_plot, ticker, show_ma=True, show_bollinger=show_bb)
        st.plotly_chart(fig_lc, use_container_width=True)

    with tab3:
        if feature_df is not None and "rsi" in feature_df.columns:
            st.subheader("RSI (Relative Strength Index)")
            import plotly.graph_objects as go

            rsi_data = df_plot["rsi"].dropna()
            fig_rsi = go.Figure()
            fig_rsi.add_trace(
                go.Scatter(
                    x=rsi_data.index,
                    y=rsi_data.values,
                    name="RSI",
                    line=dict(color="#00d4ff", width=1.5),
                )
            )
            fig_rsi.add_hline(
                y=70,
                line_dash="dot",
                line_color="red",
                annotation_text="Overbought (70)",
            )
            fig_rsi.add_hline(
                y=30,
                line_dash="dot",
                line_color="green",
                annotation_text="Oversold (30)",
            )
            fig_rsi.update_layout(
                height=300,
                title="RSI Indicator",
            )
            st.plotly_chart(fig_rsi, use_container_width=True)

            st.subheader("MACD")
            if "macd" in feature_df.columns:
                import plotly.graph_objects as go

                fig_macd = go.Figure()
                fig_macd.add_trace(
                    go.Scatter(
                        x=df_plot.index,
                        y=df_plot["macd"].values,
                        name="MACD",
                        line=dict(color="#00d4ff", width=1.5),
                    )
                )
                fig_macd.add_trace(
                    go.Scatter(
                        x=df_plot.index,
                        y=df_plot["macd_signal"].values,
                        name="Signal",
                        line=dict(color="#ff6b6b", width=1.5, dash="dot"),
                    )
                )
                fig_macd.update_layout(
                    height=280,
                    title="MACD",
                )
                st.plotly_chart(fig_macd, use_container_width=True)
        else:
            render_info_box(
                "Indikator Teknikal",
                "Jalankan Feature Engineering terlebih dahulu untuk melihat RSI dan MACD.",
                "warning",
            )

    # Heatmap korelasi
    if feature_df is not None:
        st.markdown("---")
        st.subheader("🔥 Heatmap Korelasi Fitur")
        numeric_cols = [
            c
            for c in [
                "Close",
                "daily_return",
                "ma_7",
                "ma_30",
                "momentum",
                "rsi",
                "volume_change",
                "sentiment_score",
            ]
            if c in feature_df.columns
        ]
        if len(numeric_cols) >= 3:
            fig_hm = plot_correlation_heatmap(feature_df[numeric_cols])
            st.plotly_chart(fig_hm, use_container_width=True)


# ─────────────────────────────────────────────────────────
# HALAMAN 3: MACHINE LEARNING
# ─────────────────────────────────────────────────────────
def page_machine_learning(ticker: str, feature_df: pd.DataFrame) -> None:
    """Render halaman Machine Learning."""
    st.title(f"🤖 Machine Learning — {ticker}")
    st.markdown("---")

    if feature_df is None or feature_df.empty:
        render_info_box(
            "Data Belum Tersedia",
            "Klik tombol 'Load Data' di sidebar terlebih dahulu.",
            "warning",
        )
        return

    # Tombol latih model
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        train_btn = st.button("🚀 Latih Semua Model", use_container_width=True)
    with col_info:
        st.caption(
            "Melatih Linear Regression, Random Forest, dan Gradient Boosting pada data historis."
        )

    # Deteksi stale predictor (instance lama dari sebelum hot-reload).
    # Daripada reset + retrain, kita transfer trainer lama ke wrapper baru
    # yang sudah punya predict_two_days — tanpa melatih ulang model.
    existing_predictor = st.session_state.get("predictor")
    if existing_predictor is not None and not hasattr(
        existing_predictor, "predict_two_days"
    ):
        try:
            fresh = StockPredictor(ticker)
            fresh.trainer = existing_predictor.trainer
            fresh.evaluator = existing_predictor.evaluator
            fresh._results = existing_predictor._results
            st.session_state.predictor = fresh
        except Exception:
            st.session_state.pred_results = None
            st.session_state.predictor = None

    if train_btn or st.session_state.pred_results is not None:
        if train_btn or st.session_state.pred_results is None:
            with st.spinner("⏳ Melatih model... Mohon tunggu."):
                predictor = StockPredictor(ticker)
                try:
                    results = predictor.run_full_pipeline(feature_df)
                    st.session_state.pred_results = results
                    st.session_state.predictor = predictor
                    st.success("✅ Model berhasil dilatih!")
                except Exception as e:
                    st.error(f"Error training model: {e}")
                    return

        results = st.session_state.pred_results
        predictor = st.session_state.predictor

        if not results:
            return

        # ── Prediksi Hari Ini & Besok ──
        st.subheader("🎯 Prediksi Harga — Hari Ini & H+1 (Besok)")
        best_model = results["best_model"]

        # Pastikan predictor punya predict_two_days (transfer jika stale)
        if not hasattr(predictor, "predict_two_days"):
            fresh = StockPredictor(ticker)
            fresh.trainer = predictor.trainer
            fresh.evaluator = predictor.evaluator
            fresh._results = predictor._results
            predictor = fresh
            st.session_state.predictor = fresh

        try:
            two_day = predictor.predict_two_days(feature_df, model_name=best_model)
            render_dual_prediction_banner(two_day)
            # Simpan pred hari ini ke session agar bisa dipakai AI Analysis
            st.session_state["pred_today"] = two_day["today"]
            st.session_state["pred_tomorrow"] = two_day["tomorrow"]
            st.session_state["two_day_result"] = two_day
        except Exception as e:
            st.error(f"Prediksi tidak tersedia: {e}")

        st.markdown("---")

        # ── Pilih model untuk review ──
        selected_model = st.selectbox(
            "📌 Pilih Model untuk Review",
            options=list(results["eval_results"].keys()),
        )

        eval_r = results["eval_results"].get(selected_model, {})

        # Metrik evaluasi
        st.subheader(f"📏 Metrik Evaluasi — {selected_model}")
        render_model_metrics(eval_r)

        # Grafik Aktual vs Prediksi
        st.subheader("📈 Harga Aktual vs Prediksi")
        pred_df = eval_r.get("predictions_df", pd.DataFrame())
        if not pred_df.empty:
            fig_avp = plot_actual_vs_predicted(
                pred_df["actual"],
                pred_df["predicted"].values,
                model_name=selected_model,
                ticker=ticker,
            )
            st.plotly_chart(fig_avp, use_container_width=True)

        st.markdown("---")

        # ── Perbandingan model ──
        st.subheader("🏆 Perbandingan Semua Model")
        comp_df = results["comparison_table"]
        if not comp_df.empty:
            st.dataframe(
                comp_df.style.highlight_max(
                    subset=["R² Score"], color="#1a3a2a"
                ).highlight_min(subset=["MAE", "RMSE"], color="#1a3a2a"),
                use_container_width=True,
            )
            fig_comp = plot_model_comparison(comp_df)
            st.plotly_chart(fig_comp, use_container_width=True)

        # ── Feature importance ──
        st.markdown("---")
        st.subheader("🔍 Feature Importance (Random Forest)")
        try:
            importance = predictor.trainer.get_feature_importance("RandomForest")
            fig_fi = plot_feature_importance(importance)
            st.plotly_chart(fig_fi, use_container_width=True)
        except Exception:
            pass

        # ── Tabel fitur ──
        st.subheader("🗃️ Dataset Fitur (10 Baris Terakhir)")
        render_feature_table(feature_df)


# ─────────────────────────────────────────────────────────
# HALAMAN 4: BERITA & SENTIMEN
# ─────────────────────────────────────────────────────────
def page_berita(
    ticker: str, news_df: pd.DataFrame, daily_sentiment: pd.DataFrame
) -> None:
    """Render halaman Berita & Sentimen."""
    st.title(f"📰 Berita & Analisis Sentimen — {ticker}")
    st.markdown("---")

    if news_df is None or news_df.empty:
        render_info_box(
            "Data Berita Kosong",
            "Konfigurasikan GNEWS_API_KEY di .env atau data sampel akan digunakan.",
            "warning",
        )
        return

    # Statistik sentimen
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📊 Total Berita", len(news_df))
    with col2:
        pos_pct = (
            news_df.get("sentiment_label", pd.Series()) == "Positif"
        ).mean() * 100
        st.metric("😊 Positif", f"{pos_pct:.1f}%")
    with col3:
        neg_pct = (
            news_df.get("sentiment_label", pd.Series()) == "Negatif"
        ).mean() * 100
        st.metric("😟 Negatif", f"{neg_pct:.1f}%")
    with col4:
        avg_sent = news_df.get("sentiment_score", pd.Series([0])).mean()
        st.metric("⚖️ Avg Sentimen", f"{avg_sent:+.4f}")

    st.markdown("---")

    # Pencarian Berita Kustom
    st.subheader("🔍 Cari Berita Kustom")
    col_q, col_btn_q = st.columns([3, 1])
    with col_q:
        search_query = st.text_input(
            "Masukkan kata kunci pencarian (Inggris/Indonesia)",
            placeholder="Contoh: 'Oil prices outlook' atau 'Pertamina sengketa'",
            key="news_search_input",
        )
    with col_btn_q:
        st.write("##")  # alignment
        if st.button("🔎 Cari & Terjemahkan", use_container_width=True):
            if search_query:
                with st.spinner(
                    f"Mencari berita '{search_query}' (7 hari terakhir, max 50)..."
                ):
                    fetcher = NewsFetcher()
                    # Cari berita gabungan (GNews + NewsData.io) max 50 dalam 7 hari
                    new_articles = fetcher.fetch_custom_news(
                        search_query, days_back=7, max_results=50
                    )

                    if new_articles:
                        # Auto-translate
                        st.info("🌐 Menerjemahkan berita ke Bahasa Indonesia...")
                        translated = fetcher.translate_news(new_articles)

                        # Update session state news_df
                        from src.sentiment_analysis import SentimentAnalyzer

                        analyzer = SentimentAnalyzer()

                        # Convert to DataFrame
                        temp_df = fetcher._articles_to_dataframe(translated)
                        temp_df = fetcher._clean_news_dataframe(temp_df)

                        # Re-calculate sentiment
                        temp_df = analyzer.analyze_dataframe(temp_df)

                        st.session_state.news_df = temp_df
                        st.success(f"Ditemukan {len(temp_df)} berita baru!")
                        st.rerun()
                    else:
                        st.warning("Tidak ditemukan berita untuk query tersebut.")
            else:
                st.warning("Masukkan kata kunci terlebih dahulu.")

    st.markdown("---")

    # Grafik distribusi & timeline
    col_l, col_r = st.columns([1, 2])
    with col_l:
        st.subheader("Distribusi Sentimen")
        if "sentiment_label" in news_df.columns:
            fig_dist = plot_sentiment_distribution(news_df)
            st.plotly_chart(fig_dist, use_container_width=True)

    with col_r:
        st.subheader("Timeline Sentimen Harian")
        if daily_sentiment is not None and not daily_sentiment.empty:
            fig_tl = plot_sentiment_timeline(daily_sentiment)
            st.plotly_chart(fig_tl, use_container_width=True)

    st.markdown("---")

    # Filter berita
    st.subheader("📋 Daftar Berita")
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        filter_sent = st.multiselect(
            "Filter Sentimen",
            options=["Positif", "Negatif", "Netral"],
            default=["Positif", "Negatif", "Netral"],
        )
    with col_f2:
        n_display = st.slider("Jumlah berita ditampilkan", 5, 50, 20)

    # Filter
    if "sentiment_label" in news_df.columns:
        filtered = news_df[news_df["sentiment_label"].isin(filter_sent)]
    else:
        filtered = news_df
    filtered = filtered.head(n_display)

    # Render kartu berita
    for _, row in filtered.iterrows():
        render_news_card(
            title=str(row.get("title", ""))[:120],
            source=str(row.get("source_name", "Unknown")),
            published_date=str(row.get("published_date", ""))[:10],
            sentiment_label=str(row.get("sentiment_label", "Netral")),
            sentiment_score=float(row.get("sentiment_score", 0)),
            url=str(row.get("url", "#")),
        )


def _run_ml_pipeline_with_status(ticker: str, feature_df: pd.DataFrame) -> dict:
    """Jalankan pipeline ML dengan tampilan status langkah-per-langkah."""
    with st.status(
        "⚙️ Menyiapkan Machine Learning untuk AI Analysis...", expanded=True
    ) as status:
        st.write("📦 Memuat data historis dan fitur teknikal...")
        import time

        time.sleep(0.3)

        st.write("🧠 Melatih model Linear Regression...")
        predictor = StockPredictor(ticker)
        try:
            results = predictor.run_full_pipeline(feature_df)
        except Exception as e:
            status.update(label=f"❌ Gagal melatih model: {e}", state="error")
            return {}, None

        st.write("🌲 Melatih model Random Forest...")
        time.sleep(0.2)
        st.write("📊 Mengevaluasi semua model (MAE, RMSE, R²)...")
        time.sleep(0.2)
        st.write("🏆 Memilih model terbaik berdasarkan R² Score...")
        time.sleep(0.1)
        st.write(f"✅ Selesai! Model terbaik: **{results.get('best_model', 'N/A')}**")

        status.update(
            label="✅ Machine Learning selesai! Melanjutkan ke AI Analysis...",
            state="complete",
            expanded=False,
        )

    st.session_state.pred_results = results
    st.session_state.predictor = predictor
    return results, predictor


# ─────────────────────────────────────────────────────────
# HALAMAN 5: AI ANALYSIS
# ─────────────────────────────────────────────────────────
def page_ai_analysis(
    ticker: str,
    feature_df: pd.DataFrame,
    pred_results: dict,
    news_df: pd.DataFrame,
) -> None:
    """Render halaman AI Analysis."""
    engine_type = st.session_state.get("ai_engine", "gemini")
    engine_label = "Google Gemini" if engine_type == "gemini" else "Groq Llama-3"

    st.title(f"🧠 Analisis AI Terpadu — {ticker}")
    st.markdown(
        f"Analisis otomatis menggunakan **{engine_label}** AI dengan sintesis berita dan teknikal."
    )
    st.markdown("---")

    if feature_df is None:
        render_info_box("Data Belum Tersedia", "Load data terlebih dahulu.", "warning")
        return

    # Deteksi stale predictor di AI Analysis (instance lama sebelum hot-reload).
    # Transfer trainer lama ke wrapper baru tanpa melatih ulang model.
    existing_predictor = st.session_state.get("predictor")
    if existing_predictor is not None and not hasattr(
        existing_predictor, "predict_two_days"
    ):
        try:
            fresh = StockPredictor(ticker)
            fresh.trainer = existing_predictor.trainer
            fresh.evaluator = existing_predictor.evaluator
            fresh._results = existing_predictor._results
            st.session_state.predictor = fresh
        except Exception:
            st.session_state.pred_results = None
            st.session_state.predictor = None
            pred_results = None

    # ── Auto-run ML jika belum ada ──
    if pred_results is None:
        st.info(
            "🤖 Machine Learning belum dijalankan. Menjalankan otomatis sebelum AI Analysis..."
        )
        results, predictor = _run_ml_pipeline_with_status(ticker, feature_df)
        if results:
            pred_results = results
            st.success("✅ ML selesai! Sekarang menghasilkan analisis AI...")
        else:
            render_info_box(
                "Gagal Auto-Run ML",
                "Silakan jalankan Machine Learning secara manual di tab ML.",
                "error",
            )
            return
    else:
        predictor = st.session_state.get("predictor")

    ai_analyzer = StockAIAnalyzerEngine(ticker, engine_type)
    if not ai_analyzer.llm.is_ready:
        env_var = "GEMINI_API_KEY" if engine_type == "gemini" else "GROQ_API_KEY"
        render_info_box(
            f"⚠️ {engine_label} API Tidak Aktif",
            f"Tambahkan {env_var} di file .env untuk mengaktifkan analisis AI.",
            "warning",
        )

    # Siapkan data ML terpadu
    best_model = (
        pred_results.get("best_model", "RandomForest")
        if pred_results
        else "RandomForest"
    )
    pred_res = {}
    pred_tmr = {}
    eval_res = {}
    two_day = st.session_state.get("two_day_result")
    today_date = two_day.get("today_date", "") if two_day else ""
    tomorrow_date = two_day.get("tomorrow_date", "") if two_day else ""

    if pred_results and predictor:
        try:
            if two_day:
                pred_res = two_day["today"]
                pred_tmr = two_day["tomorrow"]
            else:
                pred_res = predictor.predict_next_price(feature_df, best_model)
        except Exception:
            pass
        eval_res = pred_results.get("eval_results", {}).get(best_model, {})

    # Tampilkan ringkasan ML yang akan digunakan AI
    if pred_res:
        col_a, col_b, col_c, col_d = st.columns(4)
        with col_a:
            st.metric("🏆 Model Terbaik", best_model)
        with col_b:
            st.metric(
                "📅 Prediksi Hari Ini",
                f"Rp. {pred_res.get('predicted_price', 0):,.2f}",
                f"{pred_res.get('change_pct', 0):+.2f}%",
            )
        with col_c:
            if two_day:
                tmr = two_day["tomorrow"]
                st.metric(
                    f"🔮 Prediksi Besok (H+1)",
                    f"Rp. {tmr.get('predicted_price', 0):,.2f}",
                    f"{tmr.get('change_pct', 0):+.2f}%",
                )
            else:
                st.metric("🔮 Prediksi H+1", "—")
        with col_d:
            st.metric("🎯 Akurasi R²", f"{eval_res.get('r2', 0):.4f}")
        st.markdown("---")

    tab1, tab2, tab3 = st.tabs(
        ["📋 Analisis Komprehensif", "⚡ Quick Summary", "⚠️ Risk Analysis"]
    )

    with tab1:
        st.subheader("Analisis Saham Komprehensif")
        if st.button("🧠 Generate Analisis Lengkap", use_container_width=False):
            with st.status(
                "🧠 Menganalisis data dengan AI...", expanded=True
            ) as status:
                st.write(f"📊 Mengumpulkan data teknikal {ticker}...")
                sent_score = 0.0
                news_count = 0
                if news_df is not None and not news_df.empty:
                    sent_score = float(
                        news_df.get("sentiment_score", pd.Series([0])).mean()
                    )
                    news_count = len(news_df)

                st.write(
                    f"📰 Memproses {news_count} berita (Sentimen: {sent_score:+.2f})..."
                )
                st.write(f"🤖 Mengirim ke {engine_label} untuk analisis ensemble...")

                st.write(
                    f"📅 Prediksi Hari Ini: **Rp. {pred_res.get('predicted_price', 0):,.2f}** "
                    f"({pred_res.get('change_pct', 0):+.2f}%)"
                )
                if pred_tmr:
                    st.write(
                        f"🔮 Prediksi Besok (H+1): **Rp. {pred_tmr.get('predicted_price', 0):,.2f}** "
                        f"({pred_tmr.get('change_pct', 0):+.2f}%)"
                    )

                analysis = ai_analyzer.generate_full_analysis(
                    feature_df,
                    pred_res,
                    eval_res,
                    sent_score,
                    news_count,
                    prediction_tomorrow=pred_tmr if pred_tmr else None,
                    today_date=today_date,
                    tomorrow_date=tomorrow_date,
                )
                status.update(
                    label="✅ Analisis selesai!", state="complete", expanded=False
                )

            st.markdown(
                f"<div style='background:var(--secondary-background-color);padding:20px;border-radius:8px;"
                f"border-left:3px solid #00d4ff;line-height:1.7;'>\n\n{analysis}\n\n</div>",
                unsafe_allow_html=True,
            )

    with tab2:
        st.subheader("Ringkasan Cepat")
        if st.button("⚡ Generate Quick Summary"):
            with st.status(
                "⚡ Membuat ringkasan prediktif...", expanded=True
            ) as status:
                current = float(feature_df["Close"].iloc[-1])
                ma7 = (
                    float(feature_df["ma_7"].iloc[-1])
                    if "ma_7" in feature_df.columns
                    else current
                )
                ma30 = (
                    float(feature_df["ma_30"].iloc[-1])
                    if "ma_30" in feature_df.columns
                    else current
                )
                rsi = (
                    float(feature_df["rsi"].iloc[-1])
                    if "rsi" in feature_df.columns
                    else 50.0
                )
                sent = 0.0
                headlines = []

                pred_price_today = (
                    pred_res.get("predicted_price", current) if pred_res else current
                )
                pred_price_tmr = pred_tmr.get("predicted_price") if pred_tmr else None

                st.write(
                    f"📊 Harga terakhir: **Rp. {current:,.2f}** | "
                    f"Prediksi Hari Ini: **Rp. {pred_price_today:,.2f}**"
                    + (
                        f" | Prediksi Besok: **Rp. {pred_price_tmr:,.2f}**"
                        if pred_price_tmr
                        else ""
                    )
                )

                if news_df is not None and not news_df.empty:
                    sent = float(news_df.get("sentiment_score", pd.Series([0])).mean())
                    headlines = news_df["title"].tolist()
                    st.write(
                        f"📰 Menganalisis {len(headlines)} berita (RSI: {rsi:.1f}, Sentimen: {sent:+.2f})..."
                    )
                else:
                    st.write(
                        f"📊 Tidak ada berita; hanya data teknikal (RSI: {rsi:.1f})..."
                    )

                st.write(
                    f"🤖 Mengirim ke {engine_label} untuk menghasilkan kesimpulan..."
                )
                summary = ai_analyzer.generate_quick_summary(
                    current,
                    pred_price_today,
                    sent,
                    ma7,
                    ma30,
                    rsi=rsi,
                    news_headlines=headlines,
                    predicted_price_tomorrow=pred_price_tmr,
                    today_date=today_date,
                    tomorrow_date=tomorrow_date,
                )
                status.update(
                    label="✅ Ringkasan selesai!", state="complete", expanded=False
                )

            st.markdown(
                f"<div style='background:var(--secondary-background-color);padding:20px;border-radius:8px;"
                f"border-left:3px solid #00ff88;font-size:15px;line-height:1.8;'>\n\n"
                f"{summary}\n\n</div>",
                unsafe_allow_html=True,
            )

    with tab3:
        st.subheader("Analisis Risiko")
        if st.button("⚠️ Generate Risk Analysis"):
            with st.status("⚠️ Menganalisis profil risiko...", expanded=True) as status:
                st.write("📊 Menghitung volatilitas dan maximum drawdown...")
                st.write(f"🤖 Mengirim ke {engine_label} untuk laporan risiko...")
                risk_analysis = ai_analyzer.generate_risk_analysis(feature_df)
                status.update(
                    label="✅ Analisis risiko selesai!",
                    state="complete",
                    expanded=False,
                )

            st.markdown(
                f"<div style='background:var(--secondary-background-color);padding:20px;border-radius:8px;"
                f"border-left:3px solid #ff6b6b;line-height:1.7;'>\n\n{risk_analysis}\n\n</div>",
                unsafe_allow_html=True,
            )


# ─────────────────────────────────────────────────────────
# MAIN APPLICATION
# ─────────────────────────────────────────────────────────
def main() -> None:
    """Fungsi utama yang menjalankan seluruh dashboard."""

    # ── Render Sidebar ──
    ticker = render_sidebar()

    # Deteksi perubahan ticker
    if ticker != st.session_state.current_ticker:
        st.session_state.current_ticker = ticker
        st.session_state.data_loaded = False
        st.session_state.pred_results = None
        st.cache_data.clear()

    # ── Load Data ──
    if not st.session_state.data_loaded:
        with st.spinner(f"⏳ Memuat data {ticker}..."):
            try:
                stock_df, company_info, stats = load_stock(ticker)
                st.session_state.stock_data = stock_df
                st.session_state.company_info = company_info

                # Load berita & sentimen
                news_df, daily_sentiment = load_news(ticker)
                st.session_state.news_df = news_df
                st.session_state.daily_sentiment = daily_sentiment

                # Feature engineering
                feature_df = build_features(ticker, stock_df, daily_sentiment)
                st.session_state.feature_df = feature_df

                st.session_state.data_loaded = True

            except Exception as e:
                st.error(f"Gagal memuat data: {e}")
                st.info(
                    "Pastikan koneksi internet aktif dan library yfinance terinstal."
                )
                return

    # Ambil data dari session state
    stock_df = st.session_state.stock_data
    feature_df = st.session_state.feature_df
    news_df = st.session_state.news_df
    daily_sentiment = st.session_state.daily_sentiment
    company_info = st.session_state.company_info

    # Hitung stats ulang jika perlu
    from src.stock_data_loader import StockDataLoader

    loader = StockDataLoader(ticker)
    loader.data = stock_df
    stats = loader.get_statistics()

    # ── Navigasi Tab ──
    tab_ov, tab_vis, tab_ml, tab_news, tab_ai = st.tabs(
        [
            "🏠 Overview",
            "📊 Visualisasi",
            "🤖 Machine Learning",
            "📰 Berita",
            "🧠 AI Analysis",
        ]
    )

    with tab_ov:
        page_overview(ticker, stock_df, stats, company_info)

    with tab_vis:
        page_visualisasi(ticker, stock_df, feature_df)

    with tab_ml:
        page_machine_learning(ticker, feature_df)

    with tab_news:
        page_berita(ticker, news_df, daily_sentiment)

    with tab_ai:
        page_ai_analysis(ticker, feature_df, st.session_state.pred_results, news_df)


# ─────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    main()
