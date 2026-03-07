"""
ai_engine.py
============
Modul analisis otomatis berbasis Generative AI (Gemini & Groq).
"""

import os
import pandas as pd
import numpy as np
from typing import Dict, Optional, List
from datetime import datetime

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai.gemini_client import GeminiClient
from ai.groq_client import GroqClient
from utils.helpers import setup_logger, format_number, format_percentage, get_trend_direction

logger = setup_logger(__name__)

# System instruction untuk AI sebagai analis saham
SYSTEM_INSTRUCTION = """Kamu adalah Juri Kecerdasan Buatan (Ensemble AI) khusus saham migas Indonesia.
Tugas utamamu adalah MENGGABUNGKAN dua hasil Machine Learning:
1. ML Harga Saham (Random Forest/Linear Regression)
2. ML Sentimen Berita (Custom NLP Bahasa Indonesia)

Berdasarkan kedua data tersebut, kamu WAJIB memberikan KESIMPULAN TEGAS di awal kalimat: "PREDIKSI: NAIK" atau "PREDIKSI: TURUN" untuk harga saham besok.
Lalu jelaskan alasan logis (Chain-of-Thought) mengapa kesimpulan tersebut diambil dengan mempertimbangkan teknikal dan sentimen.
Respons HARUS menggunakan Bahasa Indonesia yang profesional. Sertakan disclaimer edukasi di akhir."""


class StockAIAnalyzerEngine:
    """
    Kelas untuk menghasilkan analisis saham otomatis menggunakan AI.
    """

    def __init__(self, ticker: str = "XOM", ai_engine: str = "gemini"):
        """
        Inisialisasi StockAIAnalyzerEngine.
        """
        self.ticker = ticker.upper()
        self.engine = ai_engine.lower()
        
        if self.engine == "groq":
            self.llm = GroqClient()
        else:
            self.llm = GeminiClient()

    def generate_full_analysis(
        self,
        stock_df: pd.DataFrame,
        prediction_result: Dict,
        eval_result: Dict,
        sentiment_score: float = 0.0,
        news_count: int = 0,
    ) -> str:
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
        rsi: float = 50.0,
        news_headlines: List[str] = None
    ) -> str:
        change_pct = (predicted_price - current_price) / current_price * 100
        direction_ml = "NAIK" if change_pct > 0 else "TURUN"
        sentiment_label = (
            "POSITIF" if sentiment_score > 0.1 else
            "NEGATIF" if sentiment_score < -0.1 else "NETRAL"
        )
        
        headlines_str = "\n".join([f"- {h}" for h in news_headlines[:5]]) if news_headlines else "Tidak ada berita terbaru."

        prompt = f"""
Berikan ringkasan prediktif mendalam untuk saham {self.ticker}.

DATA INPUT:
- Harga Saat Ini: {current_price:.2f}
- Prediksi ML Besok: {direction_ml} ({change_pct:+.2f}% ke {predicted_price:.2f})
- Sentimen Berita: {sentiment_label} (Skor: {sentiment_score:+.2f})
- RSI: {rsi:.1f}
- MA7 vs MA30: {ma_7:.2f} vs {ma_30:.2f}

BERITA TERBARU:
{headlines_str}

TUGAS:
1. Mulai dengan kalimat tegas: "KESIMPULAN AI: [NAIK/TURUN] SEBESAR [X.XX]%"
2. Berikan alasan logis mengapa angka/arah tersebut diambil (gabungan teknikal & sentimen).
3. Berikan BUKTI spesifik dari data teknikal (RSI/MA) dan potongan berita di atas yang mendukung kesimpulanmu.
4. Gunakan Bahasa Indonesia yang sangat profesional dan meyakinkan.
        """.strip()

        return self.llm.generate(prompt, SYSTEM_INSTRUCTION)

    def generate_risk_analysis(self, stock_df: pd.DataFrame) -> str:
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

    def _build_context(
        self,
        stock_df: pd.DataFrame,
        prediction_result: Dict,
        eval_result: Dict,
        sentiment_score: float,
        news_count: int,
    ) -> Dict:
        close = stock_df["Close"]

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
        roll_max = prices.cummax()
        drawdown = (prices - roll_max) / roll_max * 100
        return float(drawdown.min())


if __name__ == "__main__":
    analyzer = StockAIAnalyzerEngine("XOM")
    print("Mencoba menghasilkan ringkasan...")
    summary = analyzer.generate_quick_summary(110.5, 112.3, 0.15, 109.8, 108.2)
    print(summary)
