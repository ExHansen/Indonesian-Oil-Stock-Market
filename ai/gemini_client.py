"""
gemini_client.py
================
Modul client untuk integrasi Google Generative AI (Gemini API).
Menggunakan SDK terbaru: google-genai

Penulis: Skripsi D3 Sistem Informasi
"""

import os
from pathlib import Path
from typing import Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Muat .env secara eksplisit di sini juga
try:
    from dotenv import load_dotenv
    _env = Path(__file__).parent.parent / ".env"
    load_dotenv(dotenv_path=_env, override=True)
except Exception:
    pass

from utils.config import (
    GEMINI_API_KEY, GEMINI_MODEL_NAME,
    GEMINI_MAX_TOKENS, GEMINI_TEMPERATURE
)
from utils.helpers import setup_logger

logger = setup_logger(__name__)

# Coba import Gemini SDK baru (google-genai)
GEMINI_AVAILABLE = False
_SDK_VERSION = None
_genai_new = None
_genai_types = None
_genai_old = None

try:
    from google import genai as _genai_new
    from google.genai import types as _genai_types
    GEMINI_AVAILABLE = True
    _SDK_VERSION = "new"
    logger.info("Google GenAI SDK (google-genai) berhasil dimuat.")
except ImportError:
    try:
        import google.generativeai as _genai_old
        GEMINI_AVAILABLE = True
        _SDK_VERSION = "old"
        logger.info("Google GenerativeAI SDK (google-generativeai) dimuat sebagai fallback.")
    except ImportError:
        logger.warning("Tidak ada Gemini SDK yang tersedia. Install: pip install google-genai")


class GeminiClient:
    """
    Client untuk berinteraksi dengan Google Gemini API.
    Mendukung SDK baru (google-genai) dan SDK lama (google-generativeai).
    """

    # Model yang diprioritaskan (dari yang paling hemat quota)
    _MODEL_CANDIDATES = [
        "gemini-2.0-flash-lite",
        "gemini-flash-latest",
        "gemini-2.5-flash",
        "gemini-2.0-flash",
    ]

    def __init__(
        self,
        api_key: str = GEMINI_API_KEY,
        model_name: str = GEMINI_MODEL_NAME,
        max_tokens: int = GEMINI_MAX_TOKENS,
        temperature: float = GEMINI_TEMPERATURE,
    ):
        self.max_tokens  = max_tokens
        self.temperature = temperature
        self.is_ready    = False
        self._client     = None
        self.model_name  = model_name

        # Baca API key langsung dari env jika tidak di-pass
        effective_key = api_key or os.getenv("GEMINI_API_KEY", "")

        if not GEMINI_AVAILABLE:
            logger.warning("Gemini SDK tidak tersedia.")
            return

        if not effective_key or effective_key in ("your_gemini_api_key_here", ""):
            logger.warning("Gemini API key tidak dikonfigurasi.")
            return

        try:
            if _SDK_VERSION == "new":
                self._client = _genai_new.Client(api_key=effective_key)
            else:
                _genai_old.configure(api_key=effective_key)
                self._client = _genai_old.GenerativeModel(self.model_name)

            self.is_ready = True
            logger.info(f"Gemini API berhasil diinisialisasi. Model: {self.model_name}")
        except Exception as e:
            logger.error(f"Gagal inisialisasi Gemini API: {e}")

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> str:
        """Kirim prompt ke Gemini dan terima respons teks."""
        if not self.is_ready or self._client is None:
            return self._fallback_response()

        if _SDK_VERSION == "new":
            return self._generate_new_sdk(prompt, system_instruction)
        else:
            full_prompt = f"{system_instruction}\n\n{prompt}" if system_instruction else prompt
            return self._generate_old_sdk(full_prompt)

    def _generate_new_sdk(self, prompt: str, system_instruction: Optional[str] = None) -> str:
        """Gunakan SDK baru google-genai dengan auto-fallback ke model lain."""
        candidates = [self.model_name] + [m for m in self._MODEL_CANDIDATES if m != self.model_name]
        
        config_kwargs = {
            "max_output_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction

        for model in candidates:
            try:
                response = self._client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=_genai_types.GenerateContentConfig(**config_kwargs),
                )
                if response and response.text:
                    self.model_name = model
                    logger.info(f"Gemini berhasil dengan model: {model}")
                    return response.text.strip()
            except Exception as e:
                err = str(e)
                if "429" in err or "quota" in err.lower():
                    logger.warning(f"Quota habis untuk '{model}', coba model berikutnya...")
                    continue
                elif "404" in err or "not found" in err.lower():
                    logger.warning(f"Model '{model}' tidak tersedia, coba berikutnya...")
                    continue
                else:
                    logger.error(f"Error Gemini ({model}): {e}")
                    return self._fallback_response()

        return "⚠️ Semua model Gemini sedang tidak tersedia atau quota habis. Coba lagi nanti."

    def _generate_old_sdk(self, prompt: str) -> str:
        """Gunakan SDK lama google-generativeai (fallback)."""
        try:
            response = self._client.generate_content(
                prompt,
                generation_config=_genai_old.types.GenerationConfig(
                    max_output_tokens=self.max_tokens,
                    temperature=self.temperature,
                ),
            )
            if response and response.text:
                return response.text.strip()
            return "Gemini tidak menghasilkan respons."
        except Exception as e:
            logger.error(f"Error saat generate Gemini: {e}")
            return self._fallback_response()

    def _fallback_response(self) -> str:
        return (
            "⚠️ Gemini AI tidak bisa menghasilkan analisis saat ini.\n\n"
            "Kemungkinan penyebab:\n"
            "• Quota API habis (free tier terbatas)\n"
            "• Periksa billing di https://ai.dev/rate-limit\n"
            "• Pastikan GEMINI_API_KEY di .env sudah benar\n\n"
            "API key sudah terdeteksi, namun mungkin quota perlu direset atau upgrade plan."
        )

    def test_connection(self) -> bool:
        """Uji koneksi ke Gemini API dengan prompt sederhana."""
        test_response = self.generate("Jawab dengan 'OK' saja.")
        success = len(test_response) > 3 and "⚠️" not in test_response
        if success:
            logger.info("✓ Koneksi Gemini API berhasil.")
        else:
            logger.warning("✗ Koneksi Gemini API gagal.")
        return success
