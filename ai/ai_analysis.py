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
import sys
from datetime import datetime
from typing import Dict, Optional

import numpy as np
import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ai.gemini_client import GeminiClient
from ai.groq_client import GroqClient
from utils.helpers import (
    format_number,
    format_percentage,
    get_trend_direction,
    setup_logger,
)

logger = setup_logger(__name__)

# System instruction untuk Gemini sebagai analis saham
SYSTEM_INSTRUCTION = """Kamu adalah Juri Kecerdasan Buatan (Ensemble AI) khusus saham migas Indonesia.
Tugas utamamu adalah MENGGABUNGKAN dua hasil Machine Learning:
1. ML Harga Saham (Random Forest/Linear Regression)
2. ML Sentimen Berita (Custom NLP Bahasa Indonesia)

Kamu diberikan DUA prediksi sekaligus:
- Prediksi Hari Ini (H): harga yang diprediksi untuk hari ini berdasarkan data aktual kemarin (H-1)
- Prediksi Besok (H+1): harga yang diprediksi untuk besok berdasarkan fitur sintetis dari prediksi hari ini

Kamu WAJIB memberikan analisis dan KESIMPULAN TEGAS untuk MASING-MASING prediksi tersebut.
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
        print(
            f"DEBUG: StockAIAnalyzer inisialisasi dengan ticker={ticker}, engine={ai_engine}"
        )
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
        prediction_tomorrow: Optional[Dict] = None,
        today_date: str = "",
        tomorrow_date: str = "",
    ) -> str:
        """
        Generate analisis lengkap saham menggunakan Gemini AI.

        Parameters
        ----------
        stock_df             : pd.DataFrame — Data historis saham (dengan fitur teknikal)
        prediction_result    : dict         — Hasil prediksi hari ini (H)
        eval_result          : dict         — Hasil evaluasi model (R², RMSE, dll.)
        sentiment_score      : float        — Rata-rata skor sentimen berita
        news_count           : int          — Jumlah berita yang dianalisis
        prediction_tomorrow  : dict         — Hasil prediksi besok (H+1), opsional
        today_date           : str          — Label tanggal hari ini
        tomorrow_date        : str          — Label tanggal besok

        Returns
        -------
        str — Analisis naratif dari Gemini AI
        """
        # Siapkan konteks data
        context = self._build_context(
            stock_df,
            prediction_result,
            eval_result,
            sentiment_score,
            news_count,
            prediction_tomorrow=prediction_tomorrow,
            today_date=today_date,
            tomorrow_date=tomorrow_date,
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
        news_headlines: Optional[list] = None,
        predicted_price_tomorrow: Optional[float] = None,
        today_date: str = "",
        tomorrow_date: str = "",
    ) -> str:
        """
        Generate ringkasan cepat yang mencakup prediksi hari ini dan besok (H+1).

        Parameters
        ----------
        current_price            : float — Harga aktual terakhir (H-1)
        predicted_price          : float — Prediksi harga hari ini (H)
        sentiment_score          : float — Rata-rata skor sentimen
        ma_7                     : float — Moving average 7 hari
        ma_30                    : float — Moving average 30 hari
        rsi                      : float — RSI terkini
        news_headlines           : list  — Judul berita terbaru
        predicted_price_tomorrow : float — Prediksi harga besok (H+1)
        today_date               : str   — Label tanggal hari ini
        tomorrow_date            : str   — Label tanggal besok
        """
        change_pct_today = (
            (predicted_price - current_price) / current_price * 100
            if current_price
            else 0
        )
        direction_today = "NAIK" if change_pct_today > 0 else "TURUN"

        sentiment_label = (
            "POSITIF"
            if sentiment_score > 0.1
            else "NEGATIF"
            if sentiment_score < -0.1
            else "NETRAL"
        )
        trend_label = "BULLISH (MA7 > MA30)" if ma_7 > ma_30 else "BEARISH (MA7 < MA30)"
        rsi_label = (
            "Overbought"
            if rsi > 70
            else "Oversold"
            if rsi < 30
            else f"Normal ({rsi:.1f})"
        )

        # Bagian prediksi besok
        tomorrow_block = ""
        if predicted_price_tomorrow is not None and predicted_price > 0:
            change_pct_tmr = (
                (predicted_price_tomorrow - predicted_price) / predicted_price * 100
            )
            direction_tmr = "NAIK" if change_pct_tmr > 0 else "TURUN"
            lbl_tmr = f"({tomorrow_date})" if tomorrow_date else "(H+1)"
            tomorrow_block = (
                f"\n• Prediksi Besok {lbl_tmr} : {direction_tmr} "
                f"{change_pct_tmr:+.2f}% → Rp. {predicted_price_tomorrow:,.2f}"
            )

        lbl_today = f"({today_date})" if today_date else "(H)"

        headlines_block = ""
        if news_headlines:
            top3 = "\n  - ".join(news_headlines[:3])
            headlines_block = f"\nHeadline berita terkini:\n  - {top3}"

        prompt = f"""
Berikan ringkasan prediktif SINGKAT untuk saham {self.ticker}.

DATA TEKNIKAL:
• Harga Terakhir (H-1)      : Rp. {current_price:,.2f}
• Tren MA                   : {trend_label}
• RSI                       : {rsi_label}

HASIL MACHINE LEARNING:
• Prediksi Hari Ini {lbl_today} : {direction_today} {change_pct_today:+.2f}% → Rp. {predicted_price:,.2f}{tomorrow_block}

SENTIMEN BERITA:
• Skor NLP : {sentiment_score:+.4f} ({sentiment_label}){headlines_block}

TUGAS:
Tulis ringkasan dengan format berikut (maks 5 kalimat total):
1. **Prediksi Hari Ini:** [NAIK/TURUN] — alasan singkat (1 kalimat)
2. **Prediksi Besok (H+1):** [NAIK/TURUN] — apakah tren berlanjut atau berbalik? (1 kalimat)
3. **Sinyal Gabungan:** gabungan teknikal + sentimen mendukung atau membantah prediksi ML? (1-2 kalimat)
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
        vol = recent["rolling_volatility"].mean()
        max_dd = self._max_drawdown(stock_df["Close"])

        prompt = f"""
Analisis profil risiko saham {self.ticker} berdasarkan data berikut:
- Volatilitas rata-rata (30 hari): {vol:.4f}%
- Maximum Drawdown: {max_dd:.2f}%
- Harga tertinggi 30 hari: Rp. {float(recent["High"].max()):.2f}
- Harga terendah 30 hari: Rp. {float(recent["Low"].min()):.2f}
- Volume rata-rata: {format_number(float(recent["Volume"].mean()))}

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
                change = float(df["Close"].pct_change().iloc[-1] * 100)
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
        prediction_tomorrow: Optional[Dict] = None,
        today_date: str = "",
        tomorrow_date: str = "",
    ) -> Dict:
        """
        Susun konteks data untuk dimasukkan ke prompt AI.
        Sekarang mencakup prediksi hari ini (H) dan besok (H+1).

        Returns
        -------
        dict — Dictionary berisi semua data konteks
        """
        close = stock_df["Close"]

        # Prediksi besok (H+1)
        pred_tmr = prediction_tomorrow or {}

        return {
            "ticker": self.ticker,
            "current_price": round(float(close.iloc[-1]), 2),
            "price_1w_ago": round(float(close.iloc[-5]), 2) if len(close) >= 5 else 0,
            "price_change_1w": round(
                float((close.iloc[-1] - close.iloc[-5]) / close.iloc[-5] * 100), 2
            )
            if len(close) >= 5
            else 0,
            "ma_7": round(float(stock_df.get("ma_7", pd.Series([0])).iloc[-1]), 2),
            "ma_30": round(float(stock_df.get("ma_30", pd.Series([0])).iloc[-1]), 2),
            "rsi": round(float(stock_df.get("rsi", pd.Series([50])).iloc[-1]), 2),
            "macd": round(float(stock_df.get("macd", pd.Series([0])).iloc[-1]), 4),
            "volatility": round(
                float(stock_df.get("rolling_volatility", pd.Series([0])).iloc[-1]), 4
            ),
            "volume": int(stock_df["Volume"].iloc[-1]),
            "volume_avg": int(stock_df["Volume"].tail(30).mean()),
            # Prediksi Hari Ini (H)
            "predicted_price_today": prediction_result.get("predicted_price", 0),
            "change_pct_today": prediction_result.get("change_pct", 0),
            "direction_today": prediction_result.get("direction", "—"),
            "today_date": today_date or datetime.now().strftime("%d %B %Y"),
            # Prediksi Besok (H+1)
            "predicted_price_tomorrow": pred_tmr.get("predicted_price", None),
            "change_pct_tomorrow": pred_tmr.get("change_pct", None),
            "direction_tomorrow": pred_tmr.get("direction", "—"),
            "tomorrow_date": tomorrow_date or "",
            # Metadata model
            "best_model": prediction_result.get("model_used", "N/A"),
            "r2_score": eval_result.get("r2", 0),
            "rmse": eval_result.get("rmse", 0),
            # Sentimen
            "sentiment_score": round(sentiment_score, 4),
            "news_count": news_count,
            "analysis_date": datetime.now().strftime("%d %B %Y"),
        }

    def _build_analysis_prompt(self, ctx: Dict) -> str:
        """
        Buat prompt analisis lengkap dari konteks data.
        Mencakup dua prediksi: hari ini (H) dan besok (H+1).

        Parameters
        ----------
        ctx : dict — Konteks data saham

        Returns
        -------
        str — Prompt terstruktur untuk Gemini
        """
        sentiment_label = (
            "POSITIF 📈"
            if ctx["sentiment_score"] > 0.05
            else "NEGATIF 📉"
            if ctx["sentiment_score"] < -0.05
            else "NETRAL ➡️"
        )
        trend_label = "BULLISH" if ctx["ma_7"] > ctx["ma_30"] else "BEARISH"
        rsi_label = (
            "Overbought (>70)"
            if ctx["rsi"] > 70
            else "Oversold (<30)"
            if ctx["rsi"] < 30
            else f"Normal ({ctx['rsi']:.1f})"
        )
        macd_label = (
            "Positif (momentum naik)" if ctx["macd"] > 0 else "Negatif (momentum turun)"
        )

        # Blok prediksi hari ini
        today_lbl = f"({ctx['today_date']})" if ctx.get("today_date") else "(H)"
        today_block = (
            f"• Prediksi Hari Ini {today_lbl}\n"
            f"  - Harga Prediksi : Rp. {ctx['predicted_price_today']:,.2f}\n"
            f"  - Perubahan      : {ctx['change_pct_today']:+.4f}%\n"
            f"  - Arah           : {ctx['direction_today']}\n"
            f"  - Basis          : fitur aktual data H-1"
        )

        # Blok prediksi besok (H+1)
        if ctx.get("predicted_price_tomorrow") is not None:
            tmr_lbl = (
                f"({ctx['tomorrow_date']})" if ctx.get("tomorrow_date") else "(H+1)"
            )
            # Apakah tren berlanjut atau berbalik?
            today_dir = "NAIK" if ctx["change_pct_today"] >= 0 else "TURUN"
            tmr_dir = "NAIK" if (ctx["change_pct_tomorrow"] or 0) >= 0 else "TURUN"
            trend_continuity = (
                "✅ Tren BERLANJUT (searah)"
                if today_dir == tmr_dir
                else "🔄 Tren BERBALIK (reversal)"
            )
            tomorrow_block = (
                f"• Prediksi Besok {tmr_lbl}\n"
                f"  - Harga Prediksi : Rp. {ctx['predicted_price_tomorrow']:,.2f}\n"
                f"  - Perubahan      : {ctx['change_pct_tomorrow']:+.4f}%\n"
                f"  - Arah           : {ctx['direction_tomorrow']}\n"
                f"  - Basis          : fitur sintetis dari prediksi hari ini\n"
                f"  - Kontinuitas    : {trend_continuity}"
            )
        else:
            tomorrow_block = "• Prediksi Besok (H+1): tidak tersedia"

        return f"""
LAPORAN ANALISIS SAHAM — {ctx["ticker"]}
Tanggal Analisis: {ctx["analysis_date"]}

═══════════════════════════════════════
DATA HARGA & INDIKATOR TEKNIKAL
═══════════════════════════════════════
• Harga Terakhir (H-1) : Rp. {ctx["current_price"]:,.2f}
• Perubahan 1 Minggu   : {ctx["price_change_1w"]:+.2f}%
• Moving Average 7     : Rp. {ctx["ma_7"]:,.2f}
• Moving Average 30    : Rp. {ctx["ma_30"]:,.2f}
• Tren MA              : {trend_label}
• RSI (14)             : {rsi_label}
• MACD                 : {macd_label}
• Volatilitas          : {ctx["volatility"]:.4f}%
• Volume Hari Ini      : {format_number(ctx["volume"])} unit
• Volume Rata-rata     : {format_number(ctx["volume_avg"])} unit

═══════════════════════════════════════
HASIL MACHINE LEARNING — DUA PREDIKSI
═══════════════════════════════════════
CATATAN: Data API tersedia sampai H-1, sehingga dihasilkan dua prediksi:
  [1] Prediksi Hari Ini (H) = menggunakan fitur aktual terakhir
  [2] Prediksi Besok (H+1)  = menggunakan fitur sintetis dari hasil [1]

{today_block}

{tomorrow_block}

• Model Digunakan   : {ctx["best_model"]}
• Akurasi Model (R²): {ctx["r2_score"]:.4f}
• RMSE              : {ctx["rmse"]:.4f}

═══════════════════════════════════════
HASIL ML SENTIMEN BERITA KUSTOM
═══════════════════════════════════════
• Skor Sentimen NLP : {ctx["sentiment_score"]:+.4f} ({sentiment_label})
• Jumlah Artikel    : {ctx["news_count"]} berita diproses

TUGASMU:
Buatlah Laporan Analisis Gabungan (Ensemble Report) dengan format markdown berikut:

## 1. Prediksi Hari Ini — Analisis & Keputusan
**PREDIKSI HARI INI: [NAIK / TURUN]**
(Jelaskan mengapa model memprediksi harga bergerak ke arah tersebut hari ini.
Kaitkan dengan indikator teknikal RSI, tren MA, dan MACD yang tersedia.)

## 2. Prediksi Besok (H+1) — Analisis & Keputusan
**PREDIKSI BESOK: [NAIK / TURUN]**
(Jelaskan apakah tren hari ini BERLANJUT atau BERBALIK besok.
Apa yang menyebabkan perubahan/kelanjutan arah ini berdasarkan fitur sintetis?
Seberapa besar keyakinan terhadap prediksi H+1 mengingat ia dibangun dari prediksi, bukan data aktual?)

## 3. Sintesis Teknikal & Sentimen Berita
(Jelaskan bagaimana sentimen berita ({sentiment_label}) mendukung atau membantah
kedua prediksi ML di atas. Apakah ada divergensi antara teknikal dan sentimen?)

## 4. Tingkat Keyakinan & Risiko Utama
(Bahas akurasi model R²={ctx["r2_score"]:.4f}. Risiko apa yang paling perlu diwaspadai
untuk kedua horizon waktu ini — hari ini dan besok?)

## 5. Disclaimer
(Wajib: catatan bahwa analisis ini murni AI untuk keperluan riset akademis, bukan rekomendasi investasi.)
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
        current_price=110.50,
        predicted_price=112.30,
        sentiment_score=0.15,
        ma_7=109.80,
        ma_30=108.20,
    )
    print("\n=== QUICK SUMMARY ===")
    print(summary)
