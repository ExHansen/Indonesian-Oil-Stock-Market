#!/usr/bin/env python3
"""
test_dependencies.py
====================
Script untuk testing dan verifikasi semua dependencies terinstall dengan benar.

Mengecek:
- TensorFlow & Keras
- Protobuf (HARUS <6.0!)
- Google AI APIs (Gemini)
- Scikit-learn & ML libraries
- Streamlit & Dashboard
- Custom modules (LSTM)

Usage:
    python test_dependencies.py

Penulis: Skripsi D3 Sistem Informasi
"""

import os
import sys


def test_imports():
    """Test semua import yang diperlukan."""
    tests = []

    # ========================================
    # Test 1: TensorFlow
    # ========================================
    try:
        import tensorflow as tf

        version = tf.__version__
        major_version = int(version.split(".")[0])

        # Check jika TensorFlow terlalu lama (< 2.13)
        if major_version < 2 or (
            major_version == 2 and int(version.split(".")[1]) < 13
        ):
            tests.append(("TensorFlow", False, f"{version} (TOO OLD! Need >=2.13)"))
        else:
            tests.append(("TensorFlow", True, version))

            # Test basic operation
            try:
                _ = tf.constant([1, 2, 3])
                tests.append(("TensorFlow (Operation)", True, "Basic ops OK"))
            except Exception as e:
                tests.append(("TensorFlow (Operation)", False, str(e)))

    except ImportError as e:
        tests.append(("TensorFlow", False, f"Not installed: {e}"))

    # ========================================
    # Test 2: Keras
    # ========================================
    try:
        import keras

        version = keras.__version__
        tests.append(("Keras", True, version))

        # Test Keras Sequential
        try:
            from keras.layers import Dense
            from keras.models import Sequential

            model = Sequential([Dense(1, input_shape=(1,))])
            tests.append(("Keras (Sequential)", True, "Model creation OK"))
        except Exception as e:
            tests.append(("Keras (Sequential)", False, str(e)))

    except ImportError as e:
        tests.append(("Keras", False, f"Not installed: {e}"))

    # ========================================
    # Test 3: Protobuf (CRITICAL!)
    # ========================================
    try:
        import google.protobuf

        version = google.protobuf.__version__
        major_version = int(version.split(".")[0])

        # HARUS <6.0 untuk kompatibilitas dengan Google AI APIs
        if major_version >= 6:
            tests.append(
                (
                    "Protobuf ⚠️",
                    False,
                    f"{version} (TOO NEW! Must be <6.0 for Google AI compatibility)",
                )
            )
        else:
            tests.append(("Protobuf", True, f"{version} (Compatible)"))

    except ImportError as e:
        tests.append(("Protobuf", False, f"Not installed: {e}"))

    # ========================================
    # Test 4: Google Generative AI (Gemini)
    # ========================================
    try:
        import google.generativeai as genai

        tests.append(("Google Generative AI", True, "OK"))
    except ImportError as e:
        tests.append(("Google Generative AI", False, str(e)))

    try:
        import google.ai.generativelanguage

        tests.append(("Google AI Language", True, "OK"))
    except ImportError as e:
        tests.append(("Google AI Language", False, str(e)))

    # ========================================
    # Test 5: Streamlit
    # ========================================
    try:
        import streamlit

        version = streamlit.__version__
        tests.append(("Streamlit", True, version))
    except ImportError as e:
        tests.append(("Streamlit", False, str(e)))

    # ========================================
    # Test 6: Scikit-learn
    # ========================================
    try:
        import sklearn

        version = sklearn.__version__
        tests.append(("Scikit-learn", True, version))

        # Test basic models
        try:
            from sklearn.ensemble import RandomForestRegressor
            from sklearn.linear_model import LinearRegression

            tests.append(("Scikit-learn (Models)", True, "RF & LinReg OK"))
        except Exception as e:
            tests.append(("Scikit-learn (Models)", False, str(e)))

    except ImportError as e:
        tests.append(("Scikit-learn", False, str(e)))

    # ========================================
    # Test 7: Pandas & NumPy
    # ========================================
    try:
        import pandas as pd

        version = pd.__version__
        tests.append(("Pandas", True, version))
    except ImportError as e:
        tests.append(("Pandas", False, str(e)))

    try:
        import numpy as np

        version = np.__version__
        tests.append(("NumPy", True, version))
    except ImportError as e:
        tests.append(("NumPy", False, str(e)))

    # ========================================
    # Test 8: Plotting Libraries
    # ========================================
    try:
        import matplotlib

        tests.append(("Matplotlib", True, matplotlib.__version__))
    except ImportError as e:
        tests.append(("Matplotlib", False, str(e)))

    try:
        import plotly

        tests.append(("Plotly", True, plotly.__version__))
    except ImportError as e:
        tests.append(("Plotly", False, str(e)))

    # ========================================
    # Test 9: NLP Libraries
    # ========================================
    try:
        import nltk

        tests.append(("NLTK", True, nltk.__version__))
    except ImportError as e:
        tests.append(("NLTK", False, str(e)))

    try:
        from textblob import TextBlob

        tests.append(("TextBlob", True, "OK"))
    except ImportError as e:
        tests.append(("TextBlob", False, str(e)))

    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        tests.append(("VADER Sentiment", True, "OK"))
    except ImportError as e:
        tests.append(("VADER Sentiment", False, str(e)))

    # ========================================
    # Test 10: Custom Modules
    # ========================================
    try:
        from src.lstm_model import LSTMStockPredictor

        tests.append(("LSTM Model (Custom)", True, "OK"))
    except ImportError as e:
        tests.append(("LSTM Model (Custom)", False, str(e)))

    try:
        from src.predictor import HybridPredictor

        tests.append(("Hybrid Predictor (Custom)", True, "OK"))
    except ImportError as e:
        tests.append(("Hybrid Predictor (Custom)", False, str(e)))

    try:
        from app.ml_advanced import render_lstm_section

        tests.append(("ML Advanced UI (Custom)", True, "OK"))
    except ImportError as e:
        tests.append(("ML Advanced UI (Custom)", False, str(e)))

    # ========================================
    # Print Results
    # ========================================
    print("=" * 80)
    print("DEPENDENCY TEST RESULTS".center(80))
    print("=" * 80)
    print()

    all_passed = True
    critical_failed = False

    for name, passed, info in tests:
        if passed:
            status = "✅ PASS"
            color = ""
        else:
            status = "❌ FAIL"
            color = ""
            all_passed = False

            # Critical dependencies
            if name in ["TensorFlow", "Protobuf ⚠️", "Scikit-learn", "Pandas", "NumPy"]:
                critical_failed = True

        print(f"{status:10} | {name:30} | {info}")

    print()
    print("=" * 80)

    # Summary
    passed_count = sum(1 for _, passed, _ in tests if passed)
    total_count = len(tests)

    print(f"Results: {passed_count}/{total_count} tests passed")
    print()

    if all_passed:
        print("🎉 SUCCESS! All dependencies are correctly installed.")
        print()
        print("You can now run the system:")
        print("    streamlit run app/streamlit_app.py")
        print()
        return 0
    else:
        print("⚠️  WARNING! Some tests failed.")
        print()

        if critical_failed:
            print("🚨 CRITICAL DEPENDENCIES MISSING!")
            print()
            print("Please install missing dependencies:")
            print("    pip install -r requirements.txt")
            print()
            print("If you have protobuf 6.x error, run:")
            print("    pip uninstall -y protobuf")
            print('    pip install "protobuf>=5.26.1,<6.0.0"')
            print()

        print("For detailed troubleshooting, see: FIX_DEPENDENCIES.md")
        print()
        return 1


def test_tensorflow_gpu():
    """Test apakah TensorFlow bisa detect GPU."""
    try:
        import tensorflow as tf

        print("\n" + "=" * 80)
        print("GPU AVAILABILITY TEST".center(80))
        print("=" * 80)
        print()

        gpus = tf.config.list_physical_devices("GPU")

        if gpus:
            print(f"✅ {len(gpus)} GPU(s) detected:")
            for gpu in gpus:
                print(f"   - {gpu}")
            print()
            print("TensorFlow will use GPU for training (faster!).")
        else:
            print("ℹ️  No GPU detected.")
            print()
            print("TensorFlow will use CPU for training.")
            print("This is normal for laptops without NVIDIA GPU.")
            print()
            print("Training will be slower but still works fine.")

        print("=" * 80)
        print()

    except Exception as e:
        print(f"Cannot test GPU: {e}")


def show_versions():
    """Tampilkan versi semua packages penting."""
    print("\n" + "=" * 80)
    print("INSTALLED VERSIONS".center(80))
    print("=" * 80)
    print()

    packages = [
        "tensorflow",
        "tensorflow-cpu",
        "keras",
        "protobuf",
        "scikit-learn",
        "pandas",
        "numpy",
        "matplotlib",
        "plotly",
        "streamlit",
        "nltk",
        "textblob",
        "google-generativeai",
        "google-ai-generativelanguage",
    ]

    import importlib

    for package in packages:
        try:
            # Try different import patterns
            if package == "tensorflow-cpu":
                continue  # Skip, sama dengan tensorflow

            if package == "scikit-learn":
                mod = importlib.import_module("sklearn")
            elif package == "google-generativeai":
                mod = importlib.import_module("google.generativeai")
            elif package == "google-ai-generativelanguage":
                mod = importlib.import_module("google.ai.generativelanguage")
            else:
                mod = importlib.import_module(package)

            version = getattr(mod, "__version__", "unknown")
            print(f"{package:35} | {version}")

        except ImportError:
            print(f"{package:35} | Not installed")

    print()
    print("=" * 80)
    print()


if __name__ == "__main__":
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "STOCK AI SYSTEM - DEPENDENCY TEST".center(78) + "║")
    print("║" + "Testing TensorFlow, Keras, LSTM & All Dependencies".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")

    # Show versions
    show_versions()

    # Run main tests
    exit_code = test_imports()

    # Test GPU (optional)
    if exit_code == 0:
        test_tensorflow_gpu()

    sys.exit(exit_code)
