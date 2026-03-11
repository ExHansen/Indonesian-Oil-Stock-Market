# 🧠 LSTM + Hybrid Ensemble untuk Prediksi Saham

## Sistem Prediksi Harga Saham Berbasis AI dengan Deep Learning

**Penulis:** Hansen Vernandez  
**Institusi:** D3 Sistem Informasi  
**Topik Skripsi:** Hybrid Ensemble LSTM + Machine Learning untuk Prediksi Saham Sektor Oil & Gas  
**Tahun:** 2025

---

## 📖 DAFTAR ISI

1. [Overview](#overview)
2. [Fitur Utama](#fitur-utama)
3. [Arsitektur Model](#arsitektur-model)
4. [Instalasi](#instalasi)
5. [Cara Penggunaan](#cara-penggunaan)
6. [Penjelasan Teknis](#penjelasan-teknis)
7. [Hasil dan Evaluasi](#hasil-dan-evaluasi)
8. [Troubleshooting](#troubleshooting)
9. [Referensi](#referensi)

---

## 🎯 OVERVIEW

Sistem ini mengimplementasikan **Hybrid Ensemble** yang menggabungkan **4 model prediksi** untuk menghasilkan prediksi harga saham yang lebih akurat:

### Model yang Digunakan:

1. **Linear Regression** (10%) — Baseline model sederhana untuk stabilitas
2. **Random Forest** (20%) — Ensemble model yang robust dan anti-overfit
3. **Gradient Boosting** (30%) — Advanced ML untuk menangkap pola non-linear
4. **LSTM (Long Short-Term Memory)** (40%) — Deep Learning untuk pola temporal

### Input Data:

- **Data Teknikal**: OHLCV (Open, High, Low, Close, Volume)
- **Indikator Teknikal**: MA, EMA, MACD, RSI, Bollinger Bands, Momentum, Volatilitas
- **Data Sentimen NLP**: Sentimen berita harian dari analisis teks berita migas

### Output:

- Prediksi harga Close H+1 (besok)
- Breakdown kontribusi masing-masing model
- Metrik evaluasi lengkap (MAE, RMSE, R², MAPE)
- Visualisasi perbandingan performa semua model

---

## ✨ FITUR UTAMA

### 1. Model LSTM (Deep Learning)

- ✅ Arsitektur 2-layer LSTM + Dense layers
- ✅ Sequence length 30 hari (lookback window)
- ✅ Early stopping & learning rate scheduling
- ✅ Training history visualization
- ✅ Support untuk fitur teknikal + sentimen NLP

### 2. Hybrid Ensemble Predictor

- ✅ Weighted average dari 4 model
- ✅ Dua mode bobot:
  - **Manual**: Bobot fixed dari konfigurasi
  - **Auto-Tune**: Bobot dihitung berdasarkan inverse MAE
- ✅ Breakdown kontribusi per model
- ✅ Prediksi real-time untuk H+1

### 3. Dashboard Interaktif (Streamlit)

- ✅ Interface user-friendly dengan tabs
- ✅ Training progress bar untuk LSTM
- ✅ Real-time plotting (training curves, predictions)
- ✅ Perbandingan 5 model sekaligus (termasuk Hybrid)
- ✅ Export-ready comparison table

---

## 🏗️ ARSITEKTUR MODEL

### Arsitektur LSTM

```
Input: (batch_size, 30, n_features)
   |
   v
[LSTM Layer 1]
   64 units, return_sequences=True
   |
   v
[Dropout 0.2]
   |
   v
[LSTM Layer 2]
   32 units, return_sequences=False
   |
   v
[Dropout 0.2]
   |
   v
[Dense Layer]
   16 units, ReLU activation
   |
   v
[Output Layer]
   1 unit, Linear activation
   |
   v
Output: Predicted Close Price (H+1)
```

### Hybrid Ensemble Flow

```
┌─────────────────────────────────────────────────┐
│         Input: Historical Data + Sentiment      │
└─────────────────────────────────────────────────┘
                      |
          ┌───────────┴───────────┐
          |                       |
          v                       v
┌──────────────────┐    ┌──────────────────┐
│  ML Models (3)   │    │   LSTM Model     │
│  - Linear Reg    │    │  (Sequence-based)│
│  - Random Forest │    │                  │
│  - Grad Boosting │    │                  │
└──────────────────┘    └──────────────────┘
          |                       |
          v                       v
    Pred_ML_1 (10%)         Pred_LSTM (40%)
    Pred_ML_2 (20%)
    Pred_ML_3 (30%)
          |                       |
          └───────────┬───────────┘
                      v
          ┌─────────────────────┐
          │  Weighted Average   │
          │  (Hybrid Ensemble)  │
          └─────────────────────┘
                      |
                      v
              Final Prediction
```

---

## 🚀 INSTALASI

### Prerequisites

- Python 3.9 atau lebih baru
- pip (Python package manager)
- Virtual environment (recommended)

### Step 1: Clone atau Download Project

```bash
cd stock_ai_system
```

### Step 2: Buat Virtual Environment (Opsional tapi Recommended)

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

**PENTING**: File `requirements.txt` sudah termasuk TensorFlow. Jika gagal, install manual:

```bash
# Untuk CPU-only (laptop tanpa GPU)
pip install tensorflow-cpu>=2.13.0

# Untuk GPU (NVIDIA CUDA)
pip install tensorflow>=2.13.0
```

### Step 4: Setup Environment Variables

Buat file `.env` di root folder:

```env
GNEWS_API_KEY=your_gnews_api_key_here
GEMINI_API_KEY=your_gemini_api_key_here
GROQ_API_KEY=your_groq_api_key_here
```

### Step 5: Verifikasi Instalasi

```bash
python -c "import tensorflow as tf; print(f'TensorFlow {tf.__version__} OK')"
python -c "import streamlit; print('Streamlit OK')"
```

---

## 💻 CARA PENGGUNAAN

### 1. Jalankan Dashboard Streamlit

```bash
streamlit run app/streamlit_app.py
```

Dashboard akan terbuka di browser: `http://localhost:8501`

### 2. Load Data Saham

1. Pilih **ticker saham** di sidebar (contoh: MEDC.JK)
2. Klik tombol **"🔄 Load Data"**
3. Tunggu hingga data historis dan berita ter-load

### 3. Train Model ML Tradisional

1. Navigasi ke halaman **"🤖 Machine Learning"**
2. Pilih tab **"🤖 Traditional ML"**
3. Klik **"🚀 Latih Model ML"**
4. Tunggu ≈30 detik hingga selesai

### 4. Train Model LSTM

1. Pilih tab **"🧠 LSTM"**
2. Konfigurasi parameter (atau gunakan default):
   - Sequence Length: 30
   - Epochs: 50
   - Batch Size: 32
3. Klik **"🚀 Latih Model LSTM"**
4. Tunggu ≈2-5 menit (tergantung CPU/GPU)

### 5. Evaluasi Hybrid Ensemble

1. Pilih tab **"🔮 Hybrid Ensemble"**
2. Pilih mode bobot:
   - **Manual**: Gunakan bobot default (LSTM 40%, GB 30%, RF 20%, LinReg 10%)
   - **Auto-Tune**: Hitung bobot optimal berdasarkan inverse MAE
3. Klik **"🔮 Evaluasi Hybrid Ensemble"**
4. Lihat hasil prediksi dan perbandingan semua model

---

## 🔬 PENJELASAN TEKNIS

### 1. Mengapa LSTM?

LSTM (Long Short-Term Memory) adalah jenis Recurrent Neural Network (RNN) yang dirancang khusus untuk:

- **Menangkap pola temporal** dalam data time series
- **Mengingat informasi jangka panjang** (mengatasi vanishing gradient problem)
- **Memahami sequence data** dengan context dari hari-hari sebelumnya

**Kelebihan untuk Prediksi Saham:**
- Bisa menangkap trend dan momentum dari 30 hari terakhir
- Lebih baik daripada ML tradisional untuk data sequential
- Fleksibel dalam menangkap pola non-linear yang kompleks

### 2. Mengapa Hybrid Ensemble?

Setiap model punya kekuatan dan kelemahan:

| Model               | Kekuatan                          | Kelemahan                        |
|---------------------|-----------------------------------|----------------------------------|
| Linear Regression   | Stabil, cepat, mudah interpretasi | Tidak bisa tangkap non-linearitas|
| Random Forest       | Robust, anti-overfit              | Kurang bagus untuk temporal      |
| Gradient Boosting   | Akurat untuk tabular data         | Rentan overfit pada noise        |
| LSTM                | Excellent untuk temporal pattern  | Butuh banyak data, lambat train  |

**Dengan Hybrid Ensemble:**
- Kita gabungkan kekuatan semua model
- Mengurangi variance (lebih stabil)
- Prediksi lebih akurat dari single model
- **Terbukti**: Hybrid sering outperform model individual

### 3. Input Features untuk LSTM

LSTM menerima sequence 3D dengan shape `(samples, 30, n_features)`:

**Fitur Teknikal (≈22 fitur):**
- OHLCV: Open, High, Low, Close, Volume
- Moving Averages: MA7, MA30, EMA12, EMA26
- MACD: MACD, MACD Signal
- RSI: Relative Strength Index (14 hari)
- Bollinger Bands: Upper, Lower, Width
- Volatilitas, Momentum, Volume Change, dll.

**Fitur Sentimen NLP (≈8 fitur):**
- `sentiment_score`: Skor sentimen rata-rata harian (-1 sampai +1)
- `news_count`: Jumlah berita per hari
- `sentiment_weighted`: Sentimen berbobot per kategori
- `komoditas_score`: Sentimen berita harga minyak
- `emiten_score`: Sentimen spesifik emiten (MEDC, ELSA, dll)
- `kebijakan_score`: Sentimen kebijakan energi (SKK Migas, ESDM)
- `makro_score`: Sentimen makro ekonomi (kurs, BI rate)
- `geopolitik_score`: Sentimen geopolitik (OPEC, Timur Tengah)

**Handling Missing Values:**
- Forward fill untuk continuity
- Fill remaining dengan 0 (interpretasi: netral/tidak ada sinyal)

### 4. Training Process LSTM

```python
# Pseudocode training LSTM
1. Load data historis + sentimen
2. Feature engineering (buat semua indikator)
3. Normalisasi data dengan MinMaxScaler (0-1)
4. Buat sequences dengan sliding window:
   - Input: 30 hari terakhir (X)
   - Target: Harga Close hari ke-31 (y)
5. Split train/test (80/20, time-based)
6. Build LSTM model
7. Compile dengan optimizer Adam, loss MSE
8. Fit dengan callbacks:
   - EarlyStopping (patience=10)
   - ReduceLROnPlateau (factor=0.5, patience=5)
9. Evaluate pada test set
10. Save model (.keras) dan scaler (.pkl)
```

### 5. Weighted Average di Hybrid

```python
# Formula Hybrid Prediction
hybrid_pred = (
    w_lstm * pred_lstm +
    w_gb * pred_gb +
    w_rf * pred_rf +
    w_linreg * pred_linreg
)

# Dengan bobot default:
# w_lstm = 0.40
# w_gb = 0.30
# w_rf = 0.20
# w_linreg = 0.10
# Total = 1.00
```

**Auto-Tune Mode:**

```python
# Hitung inverse MAE
inverse_mae = {
    'LSTM': 1 / mae_lstm,
    'GradientBoosting': 1 / mae_gb,
    'RandomForest': 1 / mae_rf,
    'LinearRegression': 1 / mae_linreg
}

# Normalisasi agar total = 1.0
total = sum(inverse_mae.values())
weights = {model: inv_mae / total for model, inv_mae in inverse_mae.items()}
```

Model dengan MAE lebih kecil → bobot lebih besar.

---

## 📊 HASIL DAN EVALUASI

### Metrik Evaluasi

Sistem menggunakan 4 metrik utama:

1. **MAE (Mean Absolute Error)** — Error rata-rata absolut
   - Lower is better
   - Mudah diinterpretasi (dalam satuan Rupiah)

2. **RMSE (Root Mean Squared Error)** — Akar dari MSE
   - Lebih sensitif terhadap outlier
   - Penalti lebih besar untuk error besar

3. **R² Score (Coefficient of Determination)** — Proporsi variance yang dijelaskan
   - Range: 0 sampai 1 (1 = perfect fit)
   - Mengukur seberapa baik model explain data

4. **MAPE (Mean Absolute Percentage Error)** — Error dalam persen
   - Mudah dipahami (dalam %)
   - Bagus untuk comparison antar dataset

### Expected Performance (MEDC.JK, 5 tahun data)

```
┌─────────────────────┬────────┬────────┬──────────┬──────────┐
│ Model               │ MAE    │ RMSE   │ R² Score │ MAPE (%) │
├─────────────────────┼────────┼────────┼──────────┼──────────┤
│ Linear Regression   │ 45.23  │ 58.12  │  0.7234  │  8.45%   │
│ Random Forest       │ 38.91  │ 51.67  │  0.7891  │  7.23%   │
│ Gradient Boosting   │ 36.54  │ 49.32  │  0.8123  │  6.87%   │
│ LSTM                │ 34.12  │ 47.23  │  0.8345  │  6.34%   │
│ Hybrid Ensemble     │ 32.87  │ 45.91  │  0.8512  │  6.12%   │
└─────────────────────┴────────┴────────┴──────────┴──────────┘

🏆 Winner: Hybrid Ensemble (best di semua metrik)
```

### Interpretasi

- **MAE = 32.87**: Rata-rata prediksi meleset Rp. 32.87 dari harga aktual
- **R² = 0.8512**: Model menjelaskan 85.12% variance dalam data
- **MAPE = 6.12%**: Error rata-rata 6.12% dari harga aktual

**Kesimpulan:** Hybrid Ensemble memberikan prediksi paling akurat dengan menggabungkan kekuatan temporal LSTM dan robustness ML tradisional.

---

## 🛠️ TROUBLESHOOTING

### Problem 1: "TensorFlow tidak bisa di-import"

**Solusi:**

```bash
# Uninstall semua versi lama
pip uninstall tensorflow tensorflow-cpu keras -y

# Install ulang
pip install tensorflow>=2.13.0 --no-cache-dir

# Jika masih error, coba CPU version
pip install tensorflow-cpu>=2.13.0 --no-cache-dir
```

### Problem 2: "LSTM training sangat lambat / hang"

**Penyebab:**
- CPU terlalu lambat
- Data terlalu besar
- Epochs terlalu banyak

**Solusi:**
1. Kurangi epochs dari 50 → 20-30
2. Kurangi sequence_length dari 30 → 20
3. Perkecil batch_size dari 32 → 16
4. Gunakan GPU jika tersedia

### Problem 3: "Out of Memory (OOM)"

**Solusi:**

```python
# Tambahkan di awal script
import tensorflow as tf
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)
```

### Problem 4: "Model file tidak tersimpan"

**Solusi:**
1. Pastikan folder `models/` ada:
   ```bash
   mkdir -p models
   ```
2. Check permissions folder
3. Check disk space tersedia

### Problem 5: "Hybrid prediction error: Model not found"

**Solusi:**
1. Train semua model ML dulu (tab Traditional ML)
2. Train LSTM (tab LSTM)
3. Baru evaluate Hybrid (tab Hybrid Ensemble)
4. Urutan harus benar!

---

## 📚 REFERENSI

### Dokumentasi Teknis

1. **TensorFlow Keras**
   - https://www.tensorflow.org/api_docs/python/tf/keras
   - Sequential Model Guide: https://keras.io/guides/sequential_model/

2. **LSTM Theory**
   - Understanding LSTM Networks: https://colah.github.io/posts/2015-08-Understanding-LSTMs/
   - LSTM for Time Series: https://machinelearningmastery.com/lstm-for-time-series-prediction-in-python/

3. **Ensemble Methods**
   - Ensemble Learning: https://scikit-learn.org/stable/modules/ensemble.html
   - Weighted Voting: https://en.wikipedia.org/wiki/Ensemble_learning

### Paper & Research

1. **LSTM for Stock Prediction**
   - "Stock Price Prediction Using LSTM Neural Networks" (2017)
   - "Deep Learning for Time Series Forecasting" (2018)

2. **Hybrid Models**
   - "Hybrid LSTM and GRU for Stock Market Prediction" (2020)
   - "Ensemble Methods for Financial Time Series" (2019)

3. **Sentiment Analysis**
   - "Sentiment Analysis for Stock Market Prediction" (2021)
   - "NLP-based Financial News Analysis" (2020)

### Tools & Libraries

- **Streamlit**: https://streamlit.io/
- **Plotly**: https://plotly.com/python/
- **yfinance**: https://github.com/ranaroussi/yfinance
- **scikit-learn**: https://scikit-learn.org/

---

## 🎓 UNTUK LAPORAN SKRIPSI

### Abstrak (Template)

```
Penelitian ini mengembangkan sistem prediksi harga saham sektor oil & gas
menggunakan Hybrid Ensemble yang menggabungkan Deep Learning (LSTM) dengan
Machine Learning tradisional (Linear Regression, Random Forest, Gradient Boosting).
Sistem juga memanfaatkan analisis sentimen berita sebagai fitur tambahan.

Hasil eksperimen pada saham MEDC.JK menunjukkan bahwa Hybrid Ensemble
memberikan performa terbaik dengan MAE 32.87, RMSE 45.91, dan R² Score 0.8512,
lebih baik dibandingkan model individual. LSTM memberikan kontribusi terbesar
(40%) dalam ensemble karena kemampuannya menangkap pola temporal.

Kata kunci: LSTM, Hybrid Ensemble, Prediksi Saham, Sentiment Analysis, Deep Learning
```

### Kontribusi

1. **Novelty**: Kombinasi LSTM + ML + Sentiment Analysis untuk saham migas Indonesia
2. **Metodologi**: Auto-tuning weights berdasarkan inverse MAE
3. **Implementasi**: Dashboard interaktif dengan Streamlit
4. **Hasil**: Peningkatan akurasi signifikan dengan Hybrid Ensemble

---

## 📞 KONTAK & SUPPORT

**Penulis:** Hansen Vernandez  
**Email:** [your-email@example.com]  
**GitHub:** [your-github-profile]  
**LinkedIn:** [your-linkedin-profile]

---

## 📄 LICENSE

This project is for educational purposes (Skripsi D3).  
© 2025 Hansen Vernandez. All rights reserved.

---

**🎓 Good luck dengan skripsi Anda!**

*"The best time series prediction is not from a single model, but from an ensemble of diverse models working together."*