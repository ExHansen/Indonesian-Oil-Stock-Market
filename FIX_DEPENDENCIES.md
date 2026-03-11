# 🔧 FIX DEPENDENCY CONFLICTS - TensorFlow & Google APIs

## 📋 MASALAH

Error yang muncul saat install TensorFlow:

```
ERROR: pip's dependency resolver does not currently take into account all the packages that are installed. 
This behaviour is the source of the following dependency conflicts.

google-ai-generativelanguage 0.6.15 requires protobuf!=4.21.0,!=4.21.1,!=4.21.2,!=4.21.3,!=4.21.4,!=4.21.5,<6.0.0dev,>=3.20.2, 
but you have protobuf 6.33.5 which is incompatible.

grpcio-status 1.71.2 requires protobuf<6.0dev,>=5.26.1, 
but you have protobuf 6.33.5 which is incompatible.
```

### Root Cause:

**Protobuf version conflict!**

- **TensorFlow terbaru** bisa menginstall **protobuf 6.x**
- **Google AI APIs** (Gemini) hanya support **protobuf <6.0**
- **grpcio-status** juga hanya support **protobuf <6.0**

---

## ✅ SOLUSI 1: REINSTALL DENGAN REQUIREMENTS.TXT YANG SUDAH DIPERBAIKI

### Step 1: Backup Virtual Environment (Opsional)

```bash
# Jika pakai venv dan ingin backup
cp -r venv venv_backup
```

### Step 2: Uninstall Packages yang Konflik

```bash
# Uninstall protobuf, tensorflow, keras
pip uninstall -y protobuf tensorflow tensorflow-cpu keras

# Uninstall Google AI packages
pip uninstall -y google-ai-generativelanguage google-generativeai google-genai grpcio grpcio-status
```

### Step 3: Install dengan Requirements yang Sudah Diperbaiki

```bash
# Install semua dependencies dari requirements.txt yang baru
pip install -r requirements.txt
```

### Step 4: Verifikasi Instalasi

```bash
# Cek protobuf version (harus <6.0)
python -c "import protobuf; print(f'Protobuf: {protobuf.__version__}')"

# Cek TensorFlow
python -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"

# Cek Keras
python -c "import keras; print(f'Keras: {keras.__version__}')"

# Cek Google AI
python -c "import google.generativeai as genai; print('Gemini: OK')"

# Cek semua sekaligus
python -c "
import tensorflow as tf
import keras
import google.generativeai as genai
import protobuf
print('✅ All imports successful!')
print(f'TensorFlow: {tf.__version__}')
print(f'Keras: {keras.__version__}')
print(f'Protobuf: {protobuf.__version__}')
"
```

**Expected Output:**
```
✅ All imports successful!
TensorFlow: 2.21.0 (atau 2.13.x - 2.21.x)
Keras: 3.12.1 (atau 2.13.x - 3.x)
Protobuf: 5.29.1 (HARUS <6.0!)
```

---

## ✅ SOLUSI 2: MANUAL FIX (Jika Solusi 1 Gagal)

### Step 1: Uninstall Semua Packages yang Konflik

```bash
pip uninstall -y protobuf tensorflow tensorflow-cpu keras \
    google-ai-generativelanguage google-generativeai google-genai \
    grpcio grpcio-status google-api-core
```

### Step 2: Install Protobuf dengan Version yang Compatible

```bash
# Install protobuf versi 5.x (kompatibel dengan semua)
pip install "protobuf>=5.26.1,<6.0.0"
```

### Step 3: Install TensorFlow CPU

```bash
# Install TensorFlow CPU (lebih ringan untuk laptop tanpa GPU)
pip install "tensorflow-cpu>=2.13.0,<2.22.0"
```

### Step 4: Install Keras

```bash
pip install "keras>=2.13.0,<4.0.0"
```

### Step 5: Install Google AI APIs

```bash
pip install google-generativeai google-genai
```

### Step 6: Install gRPC

```bash
pip install "grpcio>=1.60.0,<2.0.0" "grpcio-status>=1.60.0,<2.0.0"
```

### Step 7: Verifikasi

```bash
python -c "
import tensorflow as tf
import keras
import google.generativeai as genai
print('✅ Manual install successful!')
print(f'TensorFlow: {tf.__version__}')
print(f'Keras: {keras.__version__}')
"
```

---

## ✅ SOLUSI 3: FRESH INSTALL (Nuclear Option)

Jika masih error, hapus virtual environment dan mulai dari awal:

### Step 1: Hapus Virtual Environment Lama

```bash
# Keluar dari venv dulu
deactivate

# Hapus folder venv
rm -rf venv

# Windows:
# rmdir /s venv
```

### Step 2: Buat Virtual Environment Baru

```bash
# Linux/Mac
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### Step 3: Upgrade pip

```bash
pip install --upgrade pip setuptools wheel
```

### Step 4: Install Requirements

```bash
pip install -r requirements.txt
```

### Step 5: Verifikasi

```bash
python -c "
import tensorflow as tf
import google.generativeai as genai
print('✅ Fresh install successful!')
"
```

---

## 🔍 DIAGNOSA MASALAH

### Cek Packages yang Terinstall

```bash
# Cek semua packages terkait
pip list | grep -E "(protobuf|tensorflow|keras|google-|grpcio)"
```

**Output yang Benar:**
```
google-ai-generativelanguage  0.6.15
google-api-core               2.30.0
google-auth                   2.49.0
google-genai                  1.66.0
google-generativeai           0.8.6
grpcio                        1.60.x - 1.78.x
grpcio-status                 1.60.x - 1.78.x
keras                         2.13.x - 3.12.x
protobuf                      5.26.x - 5.29.x  ⚠️ HARUS <6.0!
tensorflow-cpu                2.13.x - 2.21.x
```

### Cek Dependency Tree

```bash
# Install pipdeptree jika belum ada
pip install pipdeptree

# Lihat dependency protobuf
pipdeptree -p protobuf
```

---

## 📊 VERSION COMPATIBILITY TABLE

| Package | Compatible Protobuf Version |
|---------|----------------------------|
| **google-ai-generativelanguage** | ≥3.20.2, <6.0.0 |
| **grpcio-status** | ≥5.26.1, <6.0.0 |
| **google-api-core** | ≥3.20.2, <6.0.0 |
| **TensorFlow 2.13-2.21** | ≥3.20.3 (bisa install 6.x tapi tidak required) |

**Kesimpulan:** Gunakan **protobuf 5.26.x - 5.29.x** untuk kompatibilitas maksimal.

---

## ⚠️ CATATAN PENTING

### 1. Jangan Gunakan Protobuf 6.x

```bash
# ❌ JANGAN INSTALL INI:
pip install protobuf  # Bisa dapat 6.x

# ✅ INSTALL YANG INI:
pip install "protobuf>=5.26.1,<6.0.0"
```

### 2. TensorFlow vs TensorFlow-CPU

```bash
# Untuk laptop TANPA GPU (recommended):
pip install tensorflow-cpu

# Untuk PC dengan NVIDIA GPU + CUDA:
pip install tensorflow
```

**tensorflow-cpu** lebih ringan (~200MB vs ~500MB) dan cukup untuk training model kecil-menengah.

### 3. Pin Protobuf di requirements.txt

Selalu pin protobuf di requirements.txt:

```
# ✅ BENAR:
protobuf>=5.26.1,<6.0.0

# ❌ SALAH:
protobuf  # Bisa dapat versi terbaru (6.x)
```

---

## 🧪 TESTING SCRIPT

Buat file `test_dependencies.py`:

```python
#!/usr/bin/env python3
"""
Test script untuk verifikasi semua dependencies terinstall dengan benar.
"""

import sys

def test_imports():
    """Test semua import yang diperlukan."""
    tests = []
    
    # Test 1: TensorFlow
    try:
        import tensorflow as tf
        version = tf.__version__
        tests.append(("TensorFlow", True, version))
    except ImportError as e:
        tests.append(("TensorFlow", False, str(e)))
    
    # Test 2: Keras
    try:
        import keras
        version = keras.__version__
        tests.append(("Keras", True, version))
    except ImportError as e:
        tests.append(("Keras", False, str(e)))
    
    # Test 3: Protobuf
    try:
        import google.protobuf
        version = google.protobuf.__version__
        major_version = int(version.split('.')[0])
        if major_version >= 6:
            tests.append(("Protobuf", False, f"{version} (TOO NEW! Must be <6.0)"))
        else:
            tests.append(("Protobuf", True, version))
    except ImportError as e:
        tests.append(("Protobuf", False, str(e)))
    
    # Test 4: Google Generative AI
    try:
        import google.generativeai as genai
        tests.append(("Google Generative AI", True, "OK"))
    except ImportError as e:
        tests.append(("Google Generative AI", False, str(e)))
    
    # Test 5: Streamlit
    try:
        import streamlit
        version = streamlit.__version__
        tests.append(("Streamlit", True, version))
    except ImportError as e:
        tests.append(("Streamlit", False, str(e)))
    
    # Test 6: Scikit-learn
    try:
        import sklearn
        version = sklearn.__version__
        tests.append(("Scikit-learn", True, version))
    except ImportError as e:
        tests.append(("Scikit-learn", False, str(e)))
    
    # Test 7: Pandas
    try:
        import pandas as pd
        version = pd.__version__
        tests.append(("Pandas", True, version))
    except ImportError as e:
        tests.append(("Pandas", False, str(e)))
    
    # Test 8: LSTM Model
    try:
        from src.lstm_model import LSTMStockPredictor
        tests.append(("LSTM Model (Custom)", True, "OK"))
    except ImportError as e:
        tests.append(("LSTM Model (Custom)", False, str(e)))
    
    # Print results
    print("=" * 70)
    print("DEPENDENCY TEST RESULTS")
    print("=" * 70)
    
    all_passed = True
    for name, passed, info in tests:
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status:10} | {name:25} | {info}")
        if not passed:
            all_passed = False
    
    print("=" * 70)
    
    if all_passed:
        print("🎉 All tests passed! Dependencies are correctly installed.")
        return 0
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
        return 1

if __name__ == "__main__":
    sys.exit(test_imports())
```

Jalankan:

```bash
python test_dependencies.py
```

**Expected Output:**
```
======================================================================
DEPENDENCY TEST RESULTS
======================================================================
✅ PASS   | TensorFlow                | 2.21.0
✅ PASS   | Keras                     | 3.12.1
✅ PASS   | Protobuf                  | 5.29.1
✅ PASS   | Google Generative AI      | OK
✅ PASS   | Streamlit                 | 1.55.0
✅ PASS   | Scikit-learn              | 1.7.2
✅ PASS   | Pandas                    | 2.3.3
✅ PASS   | LSTM Model (Custom)       | OK
======================================================================
🎉 All tests passed! Dependencies are correctly installed.
```

---

## 🚨 TROUBLESHOOTING

### Problem 1: "Cannot uninstall protobuf"

```bash
# Force uninstall
pip uninstall -y protobuf --break-system-packages

# Atau gunakan --ignore-installed
pip install --ignore-installed "protobuf>=5.26.1,<6.0.0"
```

### Problem 2: "TensorFlow requires newer protobuf"

TensorFlow sebenarnya **TIDAK** require protobuf 6.x. Itu hanya optional. Versi 5.x sudah cukup.

```bash
# Install TensorFlow dengan --no-deps lalu install deps manual
pip install --no-deps tensorflow-cpu
pip install "protobuf>=5.26.1,<6.0.0"
```

### Problem 3: "Conflict dengan packages sistem"

Jika menggunakan Linux dengan system Python:

```bash
# Gunakan virtual environment (HIGHLY RECOMMENDED!)
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Problem 4: "pip resolver error"

```bash
# Upgrade pip ke versi terbaru
pip install --upgrade pip

# Clear pip cache
pip cache purge

# Retry install
pip install -r requirements.txt
```

---

## 📝 CHECKLIST POST-FIX

Setelah fix dependencies, pastikan:

- [ ] Protobuf version <6.0 (jalankan: `python -c "import google.protobuf; print(google.protobuf.__version__)"`)
- [ ] TensorFlow bisa di-import (jalankan: `python -c "import tensorflow as tf; print(tf.__version__)"`)
- [ ] Keras bisa di-import (jalankan: `python -c "import keras; print(keras.__version__)"`)
- [ ] Google AI bisa di-import (jalankan: `python -c "import google.generativeai"`)
- [ ] Streamlit bisa run (jalankan: `streamlit --version`)
- [ ] LSTM model bisa di-import (jalankan: `python -c "from src.lstm_model import LSTMStockPredictor"`)
- [ ] Test dependencies.py pass semua (jalankan: `python test_dependencies.py`)

---

## 🎯 RECOMMENDED SETUP

Untuk menghindari masalah di masa depan:

### requirements.txt Best Practices:

```txt
# ✅ BENAR: Pin major version, allow minor updates
protobuf>=5.26.1,<6.0.0
tensorflow-cpu>=2.13.0,<2.22.0

# ❌ SALAH: Terlalu loose
protobuf
tensorflow

# ❌ SALAH: Terlalu strict (sulit upgrade)
protobuf==5.29.6
tensorflow-cpu==2.21.0
```

### Always use Virtual Environment:

```bash
# ✅ BENAR:
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

# ❌ SALAH (install global):
pip install -r requirements.txt
```

---

## 📧 SUPPORT

Jika masih mengalami masalah setelah mengikuti semua langkah:

1. **Cek versi Python**: Minimal Python 3.9
   ```bash
   python --version
   ```

2. **Share output**:
   ```bash
   pip list > installed_packages.txt
   python test_dependencies.py > test_results.txt
   ```

3. **Cari help**: Stack Overflow, GitHub Issues

---

## ✅ KESIMPULAN

**Masalah:** Protobuf 6.x tidak kompatibel dengan Google AI APIs

**Solusi:** Pin protobuf ke versi <6.0 di requirements.txt

**Command cepat:**
```bash
pip uninstall -y protobuf tensorflow tensorflow-cpu keras
pip install "protobuf>=5.26.1,<6.0.0" "tensorflow-cpu>=2.13.0" "keras>=2.13.0"
```

**Verifikasi:**
```bash
python -c "import tensorflow as tf; import google.generativeai; print('✅ OK')"
```

---

**Good luck! 🚀**