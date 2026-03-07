"""
sentiment_analysis.py
=====================
Modul analisis sentimen berita khusus Migas Indonesia.
Menggunakan custom Machine Learning (MultinomialNB + TF-IDF)
yang dilatih secara otomatis (Auto-Train) pada data korpus lokal
jika model belum ada.

Output:
- compound score  : Probabilitas Positif - Probabilitas Negatif (-1 s/d +1)
- label sentimen  : Positif / Negatif / Netral
- agregasi harian : Rata-rata skor per hari

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import pickle
import pandas as pd
import numpy as np
from typing import Tuple, Optional
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.config import DATA_DIR
from utils.helpers import setup_logger, get_sentiment_label

logger = setup_logger(__name__)

# Lokasi penyimpanan model kustom
MODEL_PATH = os.path.join(DATA_DIR, "sentiment_ml_model.pkl")

# ─────────────────────────────────────────────────────────
# KORPUS SINTETIS UNTUK TRAINING (KHUSUS MIGAS INDONESIA)
# ─────────────────────────────────────────────────────────
TRAINING_DATA = [
    # POSITIF (Label 1)
    ("Laba bersih Medco Energi kuartal ini melonjak drastis berkat harga minyak", 1),
    ("Elnusa berhasil memenangkan kontrak baru untuk pengeboran sumur lepas pantai", 1),
    ("PGAS mencatatkan peningkatan tajam dalam distribusi gas bumi nasional", 1),
    ("Harga minyak dunia menguat, emiten energi diproyeksikan meraup cuan besar", 1),
    ("SKK Migas targetkan peningkatan lifting migas di atas target APBN", 1),
    ("Pertamina temukan cadangan minyak raksasa baru di blok Rokan", 1),
    ("Investasi asing di sektor migas Indonesia meningkat tajam tahun ini", 1),
    ("Kinerja saham sektor energi tercatat paling hijau di IHSG hari ini", 1),
    ("Produksi kilang berjalan efisien, margin keuntungan perusahaan naik", 1),
    ("OPEC pangkas kuota, dorong kenaikan harga minyak mentah global", 1),
    ("Aksi korporasi Medco akuisisi blok migas mendapat respons sangat baik dari pasar", 1),
    
    # NEGATIF (Label -1)
    ("Harga minyak mentah anjlok tajam memicu aksi jual investor di IHSG", -1),
    ("Laba kotor perusahaan gas negara tergerus akibat tingginya biaya operasional", -1),
    ("Ledakan di kilang minyak picu kekhawatiran gangguan pasokan energi", -1),
    ("Elnusa laporkan penurunan pendapatan di kuartal ketiga tahun ini", -1),
    ("Resesi global mengancam permintaan minyak bumi, saham migas berguguran", -1),
    ("SKK Migas sebut realisasi lifting jauh di bawah target karena pemeliharaan kilang", -1),
    ("IHSG ditutup merah terseret jatuhnya saham-saham energi terkemuka", -1),
    ("Kerugian akibat fluktuasi kurs mata uang hantam emiten oil & gas", -1),
    ("Perusahaan energi didenda karena kasus pencemaran perairan lepas pantai", -1),
    ("Kelebihan pasokan global membuat harga minyak WTI jatuh ke level terendah", -1),
    
    # NETRAL (Label 0)
    ("Rapat umum pemegang saham PGAS akan digelar minggu depan", 0),
    ("Menteri ESDM pantau cadangan energi nasional menjelang liburan", 0),
    ("Fluktuasi harga minyak mentah membuat pelaku pasar bersikap wait-and-see", 0),
    ("Saham MEDC stagnan usai laporan keuangan dirilis", 0),
    ("Volume transaksi harian sektor energi terpantau normal di Bursa Efek Indonesia", 0),
    ("Perusahaan Shell mempertimbangkan untuk merevisi peta jalan energi masa depannya", 0),
    ("Pertumbuhan lambat ekonomi tidak banyak mengubah pergerakan emiten terkait", 0),
    ("Analisa pergerakan teknikal saham energi masih sideways siang ini", 0),
    ("Investor menunggu kebijakan The Fed sebelum masuk ke sektor siklikal", 0),
    ("Pemeliharaan rutin kilang minyak berjalan sesuai dengan jadwal tahunan", 0),
]


class SentimentAnalyzer:
    """
    Kelas Analisis Sentimen menggunakan Custom TF-IDF & Multinomial Naive Bayes.
    """

    def __init__(self):
        """
        Inisialisasi Analyzer. Memuat model kustom jika ada, atau melatih baru.
        """
        self.model_pipeline = None
        self._load_or_train_model()

    def _load_or_train_model(self):
        """Memuat model dari disk (.pkl) atau melatih model baru dari korpus."""
        if os.path.exists(MODEL_PATH):
            try:
                with open(MODEL_PATH, "rb") as f:
                    self.model_pipeline = pickle.load(f)
                logger.info(f"Custom ML Sentiment Model dimuat dari: {MODEL_PATH}")
                return
            except Exception as e:
                logger.error(f"Gagal memuat model ({e}), melatih ulang...")

        # Latih model baru
        logger.info("Melatih Custom ML Sentiment Model (TF-IDF + Naive Bayes)...")
        texts = [item[0] for item in TRAINING_DATA]
        labels = [item[1] for item in TRAINING_DATA]

        pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1, 2), max_features=1000)),
            ('clf', MultinomialNB())
        ])

        pipeline.fit(texts, labels)
        self.model_pipeline = pipeline

        # Simpan model
        os.makedirs(DATA_DIR, exist_ok=True)
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(self.model_pipeline, f)
        logger.info("Model sentimen kustom berhasil dilatih dan disimpan.")

    # ─────────────────────────────────────────
    # ANALISIS SATU TEKS
    # ─────────────────────────────────────────
    def analyze_text(self, text: str) -> dict:
        """
        Analisis sentimen menggunakan custom ML pipeline.

        Parameters
        ----------
        text : str — Teks berita

        Returns
        -------
        dict — {'compound': float, 'positive': float, 'negative': float, 'neutral': float, 'label': str}
        """
        if not text or not isinstance(text, str) or text.strip() == "":
            return {
                "compound":  0.0,
                "positive":  0.0,
                "negative":  0.0,
                "neutral":   1.0,
                "label":     "Netral",
            }

        # Dapatkan probabilitas tipe [Pr(Negitif), Pr(Netral), Pr(Positif)] asumsikan urut kelas [-1, 0, 1]
        probs = self.model_pipeline.predict_proba([text])[0]
        classes = self.model_pipeline.classes_

        # Mapping probabilitas
        prob_dict = {cls: p for cls, p in zip(classes, probs)}
        
        neg_prob = prob_dict.get(-1, 0.0)
        neu_prob = prob_dict.get(0, 0.0)
        pos_prob = prob_dict.get(1, 0.0)

        # Hitung pseudo "compound" score 
        # (Selisih probabilitas pos dan neg, sehingga -1 sangat negatif, +1 sangat positif)
        compound = pos_prob - neg_prob

        # Beri toleransi untuk label netral (jika compound dekat nol atau probabilitas netral paling dominan)
        if neu_prob > max(pos_prob, neg_prob) or abs(compound) < 0.15:
            label = "Netral"
        elif compound > 0:
            label = "Positif"
        else:
            label = "Negatif"

        return {
            "compound":  round(float(compound), 4),
            "positive":  round(float(pos_prob), 4),
            "negative":  round(float(neg_prob), 4),
            "neutral":   round(float(neu_prob), 4),
            "label":     label,
        }

    # ─────────────────────────────────────────
    # ANALISIS BATCH (DataFrame)
    # ─────────────────────────────────────────
    def analyze_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = "title",
    ) -> pd.DataFrame:
        """Tambahkan kolom sentimen ke DataFrame berita menggunakan Custom ML."""
        if df.empty:
            logger.warning("DataFrame kosong, tidak ada yang dianalisis.")
            return df

        logger.info(f"Menganalisis {len(df)} berita menggunakan metode Custom ML Indo...")

        results = df[text_column].fillna("").apply(self.analyze_text)

        df["sentiment_compound"] = results.apply(lambda x: x["compound"])
        df["sentiment_positive"] = results.apply(lambda x: x["positive"])
        df["sentiment_negative"] = results.apply(lambda x: x["negative"])
        df["sentiment_neutral"]  = results.apply(lambda x: x["neutral"])
        df["sentiment_label"]    = results.apply(lambda x: x["label"])

        df["sentiment_score"] = df["sentiment_compound"]

        logger.info(
            f"Distribusi sentimen — "
            f"Positif: {(df['sentiment_label']=='Positif').sum()} | "
            f"Negatif: {(df['sentiment_label']=='Negatif').sum()} | "
            f"Netral:  {(df['sentiment_label']=='Netral').sum()}"
        )

        self._save_sentiment_cache(df)
        return df

    # ─────────────────────────────────────────
    # AGREGASI HARIAN & CACHE
    # ─────────────────────────────────────────
    def get_daily_sentiment(self, df: pd.DataFrame) -> pd.DataFrame:
        """Agregasi skor sentimen per hari untuk plot saham."""
        if "published_date" not in df.columns:
            return pd.DataFrame()

        df = df.copy()
        df["published_date"] = pd.to_datetime(df["published_date"])

        daily = df.groupby("published_date").agg(
            avg_sentiment   = ("sentiment_score", "mean"),
            max_sentiment   = ("sentiment_score", "max"),
            min_sentiment   = ("sentiment_score", "min"),
            news_count      = ("sentiment_score", "count"),
            pos_count       = ("sentiment_label", lambda x: (x == "Positif").sum()),
            neg_count       = ("sentiment_label", lambda x: (x == "Negatif").sum()),
        ).reset_index()

        daily.rename(columns={"published_date": "Date"}, inplace=True)
        daily["Date"] = pd.to_datetime(daily["Date"])
        daily = daily.set_index("Date")
        daily["sentiment_score"] = daily["avg_sentiment"].round(4)
        return daily

    def _save_sentiment_cache(self, df: pd.DataFrame) -> None:
        path = os.path.join(DATA_DIR, "news_with_sentiment_custom.csv")
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(path, index=False)

    def load_sentiment_cache(self) -> Optional[pd.DataFrame]:
        path = os.path.join(DATA_DIR, "news_with_sentiment_custom.csv")
        if os.path.exists(path):
            df = pd.read_csv(path)
            return df
        return None

# ─────────────────────────────────────────────────────────
# ENTRYPOINT TEST RUNNER
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    test_sentences = [
        "Jokowi targetkan produksi minyak 1 juta barel di sektor migas ini",
        "Elnusa dapat kecaman keras setelah tumpahan kilang di laut jawa",
        "Pemerintah pertahankan harga bensin eceran di tengah isu resesi internasional",
        "Luar biasa, rekor laba bersih perusahaan ini membuat harga naik pesat!"
    ]

    analyzer = SentimentAnalyzer()
    print("=== TEST CUSTOM INDONESIAN NLP MODEL ===")
    for t in test_sentences:
        res = analyzer.analyze_text(t)
        print(f"\nTeks: '{t}'")
        print(f"Prediksi: {res['label']} (Compound: {res['compound']:+.3f})")
        print(f"Prob Pos/Neg/Neu: {res['positive']:.2f} / {res['negative']:.2f} / {res['neutral']:.2f}")
