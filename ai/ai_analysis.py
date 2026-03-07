"""
ai_analysis.py
==============
Modul analisis otomatis berbasis Generative AI (Gemini).

Menghasilkan analisis naratif saham berdasarkan:
- Hasil prediksi Machine Learning
- Indikator teknikal (MA, RSI, MACD)
- Sentimen berita terkini
- Volume trading
- Tren harga historis

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Optional
from datetime import datetime

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai.gemini_client import GeminiClient
from ai.groq_client import GroqClient
from utils.helpers import setup_logger, format_number, format_percentage, get_trend_direction

logger = setup_logger(__name__)

# System instruction untuk Gemini sebagai analis saham
SYSTEM_INSTRUCTION = """Kamu adalah Juri Kecerdasan Buatan (Ensemble AI) khusus saham migas Indonesia.
Tugas utamamu adalah MENGGABUNGKAN dua hasil Machine Learning:
1. ML Harga Saham (Random Forest/Linear Regression)
2. ML Sentimen Berita (Custom NLP Bahasa Indonesia)

Berdasarkan kedua data tersebut, kamu WAJIB memberikan KESIMPULAN TEGAS di awal kalimat: "PREDIKSI: NAIK" atau "PREDIKSI: TURUN" untuk harga saham besok.
Lalu jelaskan alasan logis (Chain-of-Thought) mengapa kesimpulan tersebut diambil dengan mempertimbangkan teknikal dan sentimen.
Respons HARUS menggunakan Bahasa Indonesia yang profesional. Sertakan disclaimer edukasi di akhir."""


class StockAIAnalyzerEngine:
    """
    Kelas untuk menghasilkan analisis saham otomatis menggunakan Gemini AI.

    Attributes
    ----------
    gemini : GeminiClient — Client untuk API Gemini
    ticker : str          — Kode ticker saham yang dianalisis
    """

    def __init__(self, ticker: str = "XOM", ai_engine: str = "gemini"):
        """
        Inisialisasi StockAIAnalyzer.

        Parameters
        ----------
        ticker : str — Kode ticker saham
        ai_engine : str — Mesin AI yang digunakan ('gemini' atau 'groq')
        """
        print(f"DEBUG: StockAIAnalyzer inisialisasi dengan ticker={ticker}, engine={ai_engine}")
        self.ticker = ticker.upper()
        self.engine = ai_engine.lower()
        
        if self.engine == "groq":
            self.llm = GroqClient()
        else:
            self.llm = GeminiClient()

    # ─────────────────────────────────────────
    # ANALISIS KOMPREHENSIF
    # ─────────────────────────────────────────
    def generate_full_analysis(
        self,
        stock_df: pd.DataFrame,
        prediction_result: Dict,
        eval_result: Dict,
        sentiment_score: float = 0.0,
        news_count: int = 0,
    ) -> str:
        """
        Generate analisis lengkap saham menggunakan Gemini AI.

        Parameters
        ----------
        stock_df          : pd.DataFrame — Data historis saham (dengan fitur teknikal)
        prediction_result : dict         — Hasil prediksi model ML
        eval_result       : dict         — Hasil evaluasi model (R², RMSE, dll.)
        sentiment_score   : float        — Rata-rata skor sentimen berita
        news_count        : int          — Jumlah berita yang dianalisis

        Returns
        -------
        str — Analisis naratif dari Gemini AI
        """
        # Siapkan konteks data
        context = self._build_context(
            stock_df, prediction_result, eval_result,
            sentiment_score, news_count
        )

        # Buat prompt
        prompt = self._build_analysis_prompt(context)

        # Kirim ke LLM
        logger.info(f"[{self.ticker}] Menghasilkan analisis AI via {self.engine}...")
        analysis = self.llm.generate(prompt, SYSTEM_INSTRUCTION)
        return analysis

    def generate_quick_summary(
        self,
        current_price: float,
        predicted_price: float,
        sentiment_score: float,
        ma_7: float,
        ma_30: float,
    ) -> str:
        change_pct = (predicted_price - current_price) / current_price * 100
        direction_ml = "NAIK" if change_pct > 0 else "TURUN"
        sentiment_label = (
            "POSITIF" if sentiment_score > 0.1 else
            "NEGATIF" if sentiment_score < -0.1 else "NETRAL"
        )

        prompt = f"""
Berikan ringkasan prediktif SUPER SINGKAT (maks 3 kalimat) untuk saham {self.ticker}.
Data ML Harga Saham memprediksi H+1: {direction_ml} ({change_pct:+.2f}% ke Rp. {predicted_price:.2f}).
Data ML Sentimen Berita mengindikasikan: {sentiment_label} (skor {sentiment_score:+.2f}).

TUGAS: Tulis tegas "KESIMPULAN AI: NAIK/TURUN" di awal kalimat berdasarkan gabungan data di atas, diikuti 1-2 kalimat alasan.
        """.strip()

        return self.llm.generate(prompt, SYSTEM_INSTRUCTION)

    def generate_risk_analysis(self, stock_df: pd.DataFrame) -> str:
        """
        Generate analisis risiko dan volatilitas saham.

        Parameters
        ----------
        stock_df : pd.DataFrame — Data historis saham

        Returns
        -------
        str — Analisis risiko dari Gemini AI
        """
        if "rolling_volatility" not in stock_df.columns:
            return "Data volatilitas tidak tersedia."

        recent = stock_df.tail(30)
        vol    = recent["rolling_volatility"].mean()
        max_dd = self._max_drawdown(stock_df["Close"])

        prompt = f"""
Analisis profil risiko saham {self.ticker} berdasarkan data berikut:
- Volatilitas rata-rata (30 hari): {vol:.4f}%
- Maximum Drawdown: {max_dd:.2f}%
- Harga tertinggi 30 hari: Rp. {float(recent['High'].max()):.2f}
- Harga terendah 30 hari: Rp. {float(recent['Low'].min()):.2f}
- Volume rata-rata: {format_number(float(recent['Volume'].mean()))}

Berikan analisis risiko mencakup: tingkat risiko, penyebab volatilitas, dan saran manajemen risiko
untuk investor di sektor oil & gas.
        """.strip()

        return self.llm.generate(prompt, SYSTEM_INSTRUCTION)

    def generate_market_outlook(
        self,
        tickers_data: Dict[str, pd.DataFrame],
    ) -> str:
        """
        Generate outlook pasar untuk beberapa saham sekaligus.

        Parameters
        ----------
        tickers_data : dict — {ticker: stock_df}

        Returns
        -------
        str — Outlook pasar dari Gemini AI
        """
        summaries = []
        for ticker, df in tickers_data.items():
            if df is not None and not df.empty:
                current = float(df["Close"].iloc[-1])
                change  = float(df["Close"].pct_change().iloc[-1] * 100)
                summaries.append(f"- {ticker}: Rp. {current:.2f} ({change:+.2f}%)")

        stocks_info = "\n".join(summaries) if summaries else "Data tidak tersedia"

        prompt = f"""
Berikan market outlook untuk sektor Oil & Gas berdasarkan pergerakan saham berikut:
{stocks_info}

Tanggal analisis: {datetime.now().strftime("%d %B %Y")}

Analisis mencakup:
1. Kondisi pasar saat ini
2. Faktor fundamental yang mempengaruhi
3. Prospek jangka pendek (1-3 bulan)
4. Rekomendasi umum (bukan rekomendasi investasi spesifik)
        """.strip()

        return self.llm.generate(prompt, SYSTEM_INSTRUCTION)

    # ─────────────────────────────────────────
    # HELPER: SUSUN KONTEKS DATA
    # ─────────────────────────────────────────
    def _build_context(
        self,
        stock_df: pd.DataFrame,
        prediction_result: Dict,
        eval_result: Dict,
        sentiment_score: float,
        news_count: int,
    ) -> Dict:
        """
        Susun konteks data untuk dimasukkan ke prompt AI.

        Returns
        -------
        dict — Dictionary berisi semua data konteks
        """
        close = stock_df["Close"]
        recent = stock_df.tail(7)

        return {
            "ticker":           self.ticker,
            "current_price":    round(float(close.iloc[-1]), 2),
            "price_1w_ago":     round(float(close.iloc[-5]), 2) if len(close) >= 5 else 0,
            "price_change_1w":  round(float((close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] * 100), 2) if len(close) >= 5 else 0,
            "ma_7":             round(float(stock_df.get("ma_7", pd.Series([0])).iloc[-1]), 2),
            "ma_30":            round(float(stock_df.get("ma_30", pd.Series([0])).iloc[-1]), 2),
            "rsi":              round(float(stock_df.get("rsi", pd.Series([50])).iloc[-1]), 2),
            "volatility":       round(float(stock_df.get("rolling_volatility", pd.Series([0])).iloc[-1]), 4),
            "volume":           int(stock_df["Volume"].iloc[-1]),
            "volume_avg":       int(stock_df["Volume"].tail(30).mean()),
            "predicted_price":  prediction_result.get("predicted_price", 0),
            "change_pct":       prediction_result.get("change_pct", 0),
            "best_model":       prediction_result.get("model_used", "N/A"),
            "r2_score":         eval_result.get("r2", 0),
            "rmse":             eval_result.get("rmse", 0),
            "sentiment_score":  round(sentiment_score, 4),
            "news_count":       news_count,
            "analysis_date":    datetime.now().strftime("%d %B %Y"),
        }

    def _build_analysis_prompt(self, ctx: Dict) -> str:
        """
        Buat prompt analisis lengkap dari konteks data.

        Parameters
        ----------
        ctx : dict — Konteks data saham

        Returns
        -------
        str — Prompt terstruktur untuk Gemini
        """
        sentiment_label = (
            "POSITIF 📈" if ctx["sentiment_score"] > 0.05 else
            "NEGATIF 📉" if ctx["sentiment_score"] < -0.05 else
            "NETRAL ➡️"
        )
        trend_label = "BULLISH" if ctx["ma_7"] > ctx["ma_30"] else "BEARISH"
        rsi_label   = (
            "Overbought (>70)" if ctx["rsi"] > 70 else
            "Oversold (<30)"   if ctx["rsi"] < 30 else
            f"Normal ({ctx['rsi']:.1f})"
        )

        return f"""
LAPORAN ANALISIS SAHAM — {ctx['ticker']}
Tanggal: {ctx['analysis_date']}

═══════════════════════════════════════
DATA HARGA & TEKNIKAL
═══════════════════════════════════════
• Harga Saat Ini    : Rp. {ctx['current_price']}
• Perubahan 1 Minggu: {ctx['price_change_1w']:+.2f}%
• Moving Average 7  : Rp. {ctx['ma_7']}
• Moving Average 30 : Rp. {ctx['ma_30']}
• Tren MA           : {trend_label}
• RSI (14)          : {rsi_label}
• Volatilitas       : {ctx['volatility']:.4f}%
• Volume Hari Ini   : {format_number(ctx['volume'])} unit
• Volume Rata-rata  : {format_number(ctx['volume_avg'])} unit

═══════════════════════════════════════
HASIL MACHINE LEARNING (PREDIKSI ESOK HARI)
═══════════════════════════════════════
• Prediksi ML Teknikal : Harga bergerak {ctx['change_pct']:+.4f}% ke nilai Rp{ctx['predicted_price']}
• Model Digunakan      : {ctx['best_model']}
• Akurasi Model (R²)   : {ctx['r2_score']:.4f}

═══════════════════════════════════════
HASIL ML SENTIMEN BERITA KUSTOM
═══════════════════════════════════════
• Skor Sentimen NLP : {ctx['sentiment_score']:+.4f} ({sentiment_label})
• Jumlah Artikel    : {ctx['news_count']} berita diproses

TUGASMU:
Buatlah Laporan Analisis Gabungan (Ensemble Report) dengan format markdown berikut:

## 1. Kesimpulan Cepat (Keputusan AI)
**PREDIKSI FINAL: [NAIK / TURUN]** 
(Tulis NAIK atau TURUN di baris atas dengan *bold*, lalu sambung dengan 1 paragraf ringkas berisi alasan utama kenapa diprediksi seperti itu berdasarkan 2 output ML di atas).

## 2. Sintesis Teknikal & Sentimen
(Jelaskan hubungan antara indikator teknikal (RSI, MA) terhadap sentimen berita yang sedang beredar. Apakah berita mendukung tren teknikal atau membantahnya?)

## 3. Tingkat Keyakinan Model & Risiko
(Bahas keakuratan ML Prediksi (R²) yang dipadukan dengan sentimen NLP kustom. Seberapa yakin kamu dengan prediksi "NAIK/TURUN" tersebut, apa risiko fundamental terbesarnya besok?)

## 4. Disclaimer
(Wajib: catatan bahwa analisis ini murni AI untuk keperluan riset, jangan dipakai trading buta).
        """.strip()

    def _max_drawdown(self, prices: pd.Series) -> float:
        """
        Hitung Maximum Drawdown dari series harga.

        Parameters
        ----------
        prices : pd.Series — Series harga penutupan

        Returns
        -------
        float — Maximum Drawdown dalam persen
        """
        roll_max = prices.cummax()
        drawdown = (prices - roll_max) / roll_max * 100
        return float(drawdown.min())


# ─────────────────────────────────────────────────────────
# ENTRYPOINT
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    analyzer = StockAIAnalyzerEngine("XOM")

    # Test quick summary (tanpa API key asli)
    summary = analyzer.generate_quick_summary(
        current_price   = 110.50,
        predicted_price = 112.30,
        sentiment_score = 0.15,
        ma_7            = 109.80,
        ma_30           = 108.20,
    )
    print("\n=== QUICK SUMMARY ===")
    print(summary)
