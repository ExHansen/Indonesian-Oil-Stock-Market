# ⚡ QUICK FIX - Dependency Conflict (Protobuf)

## 🔴 ERROR YANG MUNCUL:

```
ERROR: pip's dependency resolver does not currently take into account all the packages...
google-ai-generativelanguage requires protobuf<6.0.0dev, but you have protobuf 6.33.5
grpcio-status requires protobuf<6.0dev, but you have protobuf 6.33.5
```

## ✅ SOLUSI CEPAT (5 MENIT):

### Step 1: Uninstall Packages yang Konflik

```bash
pip uninstall -y protobuf tensorflow tensorflow-cpu keras google-ai-generativelanguage google-generativeai grpcio grpcio-status
```

### Step 2: Install Protobuf yang Compatible (<6.0)

```bash
pip install "protobuf>=5.26.1,<6.0.0"
```

### Step 3: Install TensorFlow & Keras

```bash
# Untuk laptop TANPA GPU (recommended):
pip install "tensorflow-cpu>=2.13.0,<2.22.0"

# ATAU untuk PC dengan NVIDIA GPU:
pip install "tensorflow>=2.13.0,<2.22.0"
```

### Step 4: Install Google AI APIs

```bash
pip install google-generativeai google-genai
```

### Step 5: Verifikasi

```bash
python -c "import tensorflow as tf; import google.generativeai; print('✅ SUCCESS!')"
```

---

## 🎯 ALTERNATIF: Install Ulang Semua

Jika masih error, gunakan requirements.txt yang sudah diperbaiki:

```bash
# Uninstall semua yang konflik
pip uninstall -y protobuf tensorflow tensorflow-cpu keras google-ai-generativelanguage google-generativeai google-genai grpcio grpcio-status google-api-core

# Install ulang dari requirements.txt
pip install -r requirements.txt
```

---

## 🧪 TEST DEPENDENCIES

Jalankan test script untuk memastikan semua OK:

```bash
python test_dependencies.py
```

**Expected Output:**
```
✅ PASS   | TensorFlow                | 2.21.0
✅ PASS   | Keras                     | 3.12.1
✅ PASS   | Protobuf                  | 5.29.1 (Compatible)
✅ PASS   | Google Generative AI      | OK
...
🎉 SUCCESS! All dependencies are correctly installed.
```

---

## ❓ KENAPA TERJADI CONFLICT?

- **TensorFlow 2.21** bisa install **protobuf 6.x** (opsional, tidak wajib)
- **Google AI APIs** (Gemini) **HANYA support protobuf <6.0**
- Saat pip install TensorFlow, kadang ikut upgrade protobuf ke 6.x
- **Solusi:** Pin protobuf ke **5.x** yang kompatibel dengan semua

---

## 📊 VERSION YANG BENAR:

```
protobuf                      5.26.x - 5.29.x  ✅
tensorflow atau tensorflow-cpu  2.13.x - 2.21.x  ✅
keras                         2.13.x - 3.12.x  ✅
google-generativeai           0.8.x            ✅
```

---

## 🚨 JIKA MASIH ERROR:

### Option 1: Fresh Install (Nuclear Option)

```bash
# Keluar dari venv
deactivate

# Hapus venv
rm -rf venv

# Buat baru
python3 -m venv venv
source venv/bin/activate

# Install
pip install -r requirements.txt
```

### Option 2: Baca Dokumentasi Lengkap

Lihat file: **`FIX_DEPENDENCIES.md`** untuk troubleshooting detail.

---

## ✅ CHECKLIST

- [ ] Protobuf version <6.0? → `python -c "import google.protobuf; print(google.protobuf.__version__)"`
- [ ] TensorFlow bisa import? → `python -c "import tensorflow as tf"`
- [ ] Google AI bisa import? → `python -c "import google.generativeai"`
- [ ] Test script pass? → `python test_dependencies.py`

---

## 🎯 SETELAH FIX BERHASIL:

```bash
# Jalankan dashboard
streamlit run app/streamlit_app.py

# Pastikan LSTM tab muncul di halaman Machine Learning
```

---

**🚀 Good luck! Jika masih stuck, baca `FIX_DEPENDENCIES.md` untuk solusi lengkap.**