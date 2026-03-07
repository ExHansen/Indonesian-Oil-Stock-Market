# 📊 Stock AI Analysis System — Oil & Gas Sector

> **Skripsi D3 Sistem Informasi**  
> Topik: *Artificial Intelligence untuk Analisis dan Prediksi Harga Saham Sektor Oil & Gas*

---

## 📖 Deskripsi Proyek

Sistem ini membangun pipeline lengkap untuk **analisis dan prediksi harga saham** di sektor minyak dan gas (Oil & Gas) menggunakan pendekatan multi-sumber data:

- **Data Historis Saham** dari Yahoo Finance (yfinance)
- **Berita Keuangan** dari NewsAPI
- **Analisis Sentimen** menggunakan VADER & TextBlob
- **Machine Learning** (Linear Regression, Random Forest, Gradient Boosting)
- **Generative AI** (Google Gemini) untuk analisis naratif otomatis
- **Dashboard Interaktif** berbasis Streamlit

Sistem dirancang modular, bersih, dan dapat didemonstrasikan dalam sidang skripsi.

---

## 🏗️ Arsitektur Sistem

```
┌──────────────────────────────────────────────────────────┐
│                    STOCK AI SYSTEM                        │
├──────────────┬────────────────┬──────────────────────────┤
│  DATA LAYER  │  PROCESSING    │  PRESENTATION            │
│              │  LAYER         │  LAYER                   │
│ • yfinance   │ • Feature Eng  │ • Streamlit Dashboard    │
│ • NewsAPI    │ • ML Models    │ • Plotly Charts          │
│ • CSV Cache  │ • Evaluation   │ • AI Analysis Widget     │
└──────────────┴────────────────┴──────────────────────────┘
```

---

## 🔄 Pipeline Data

```
Yahoo Finance ──► StockDataLoader ──┐
                                    ├──► FeatureEngineer ──► ModelTrainer ──► StockPredictor
NewsAPI ──────► NewsFetcher ────────┤                              │
                    │               │                              ▼
                    ▼               │                         ModelEvaluator
             SentimentAnalyzer ─────┘                             │
                                                                   ▼
                                                          Dashboard Streamlit
                                                                   │
                                                                   ▼
                                                          GeminiClient ──► AI Analysis
```

---

## 📁 Struktur Proyek

```
stock_ai_system/
│
├── data/                          # Data cache CSV
│   ├── XOM_historical.csv
│   ├── news_data.csv
│   └── features_combined.csv
│
├── models/                        # Model ML tersimpan (.pkl)
│   ├── XOM_RandomForest_model.pkl
│   └── XOM_metadata.json
│
├── src/                           # Modul utama
│   ├── stock_data_loader.py       # Pengambilan data saham
│   ├── news_fetcher.py            # Pengambilan berita
│   ├── sentiment_analysis.py      # Analisis sentimen
│   ├── feature_engineering.py     # Rekayasa fitur
│   ├── train_model.py             # Pelatihan model ML
│   ├── evaluate_model.py          # Evaluasi model
│   └── predictor.py               # Pipeline prediksi
│
├── ai/                            # Modul Generative AI
│   ├── gemini_client.py           # Client API Gemini
│   └── ai_analysis.py             # Analisis otomatis AI
│
├── app/                           # Dashboard Streamlit
│   ├── streamlit_app.py           # Aplikasi utama
│   ├── components.py              # Komponen UI reusable
│   └── charts.py                  # Grafik Plotly
│
├── utils/                         # Utilitas bersama
│   ├── config.py                  # Konfigurasi global
│   └── helpers.py                 # Fungsi pembantu
│
├── notebooks/
│   └── exploration.ipynb          # Notebook eksplorasi data
│
├── .env.example                   # Template environment variables
├── requirements.txt               # Dependensi Python
└── README.md                      # Dokumentasi proyek
```

---

## 🚀 Cara Instalasi

### 1. Clone atau Download Proyek

```bash
git clone https://github.com/username/stock_ai_system.git
cd stock_ai_system
```

### 2. Buat Virtual Environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependensi

```bash
pip install -r requirements.txt
```

### 4. Konfigurasi API Keys

```bash
# Salin template .env
cp .env.example .env

# Edit .env dengan API key Anda:
# NEWS_API_KEY=xxx   -> https://newsapi.org/
# GEMINI_API_KEY=xxx -> https://makersuite.google.com/
```

> **Catatan:** Sistem tetap berjalan tanpa API key dengan menggunakan data sampel (demo mode).

---

## ▶️ Cara Menjalankan

### Jalankan Dashboard Streamlit

```bash
streamlit run app/streamlit_app.py
```

Dashboard akan terbuka otomatis di browser: `http://localhost:8501`

### Jalankan Modul Secara Mandiri

```bash
# Test pengambilan data saham
python src/stock_data_loader.py

# Test analisis sentimen
python src/sentiment_analysis.py

# Test feature engineering
python src/feature_engineering.py
```

---

## 🧰 Teknologi & Library

| Kategori          | Library                            |
|-------------------|------------------------------------|
| Data Saham        | `yfinance`, `pandas`, `numpy`      |
| Berita            | `requests` (NewsAPI)               |
| Sentimen          | `vaderSentiment`, `textblob`       |
| Machine Learning  | `scikit-learn`, `joblib`           |
| Generative AI     | `google-generativeai`              |
| Visualisasi       | `plotly`, `matplotlib`, `seaborn`  |
| Dashboard         | `streamlit`                        |
| Utilities         | `python-dotenv`                    |

---

## 📊 Fitur Teknikal yang Diimplementasikan

| Fitur               | Deskripsi                              |
|---------------------|----------------------------------------|
| Daily Return        | Persentase perubahan harga harian      |
| MA 7 Hari           | Moving average jangka pendek           |
| MA 30 Hari          | Moving average jangka panjang          |
| EMA 12 & 26         | Exponential Moving Average             |
| MACD                | Moving Average Convergence Divergence  |
| RSI (14)            | Relative Strength Index                |
| Bollinger Bands     | Upper/Lower band ± 2σ                  |
| Rolling Volatility  | Std dev return bergulir 7 hari         |
| Momentum            | Selisih harga N hari                   |
| Sentiment Score     | Skor sentimen berita harian            |

---

## 🤖 Model Machine Learning

| Model              | Deskripsi                                        |
|--------------------|--------------------------------------------------|
| Linear Regression  | Baseline regresi linear sederhana                |
| Random Forest      | Ensemble 100 decision trees dengan bagging       |
| Gradient Boosting  | Boosting sequential untuk meminimalkan error     |

**Metrik Evaluasi:** MAE, MSE, RMSE, R², MAPE, Directional Accuracy

---

## ⚠️ Disclaimer

> Sistem ini dibuat **untuk keperluan akademis dan penelitian skripsi** semata.  
> Hasil prediksi **bukan merupakan rekomendasi investasi**.  
> Investasi saham memiliki risiko. Selalu konsultasikan dengan ahli keuangan sebelum berinvestasi.

---

## 👤 Informasi Penulis

- **Program Studi:** D3 Sistem Informasi  
- **Topik Skripsi:** Artificial Intelligence untuk Analisis dan Prediksi Harga Saham Sektor Oil & Gas  
- **Tahun:** 2024
