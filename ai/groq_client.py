"""
groq_client.py
================
Modul client alternatif untuk integrasi API Groq (Llama-3 Pilihan Utama).
Groq menggunakan arsitektur LPU untuk inference ultra-cepat.

Penulis: Skripsi D3 Sistem Informasi
"""

import os
from pathlib import Path
from typing import Optional

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Muat .env secara eksplisit
try:
    from dotenv import load_dotenv
    _env = Path(__file__).parent.parent / ".env"
    load_dotenv(dotenv_path=_env, override=True)
except Exception:
    pass

import utils.config
GROQ_KEY = getattr(utils.config, 'GROQ_KEY', os.getenv("GROQ_API_KEY", ""))
GROQ_MODEL_NAME = getattr(utils.config, 'GROQ_MODEL_NAME', "llama3-70b-8192")
GROQ_MAX_TOKENS = getattr(utils.config, 'GROQ_MAX_TOKENS', 2048)
GROQ_TEMPERATURE = getattr(utils.config, 'GROQ_TEMPERATURE', 0.7)
from utils.helpers import setup_logger

logger = setup_logger(__name__)

GROQ_AVAILABLE = False
try:
    from groq import Groq
    GROQ_AVAILABLE = True
except ImportError:
    pass


class GroqClient:
    """
    Client untuk berinteraksi dengan API Groq.
    Menjalankan model seperti llama3-70b-8192 atau mixtral-8x7b-32768.
    """

    def __init__(
        self,
        api_key: str = GROQ_KEY,
        model_name: str = GROQ_MODEL_NAME,
        max_tokens: int = GROQ_MAX_TOKENS,
        temperature: float = GROQ_TEMPERATURE,
    ):
        self.max_tokens  = max_tokens
        self.temperature = temperature
        self.is_ready    = False
        self._client     = None
        self.model_name  = model_name

        effective_key = api_key or os.getenv("GROQ_API_KEY", "")

        if not GROQ_AVAILABLE:
            logger.warning("Library 'groq' belum terinstall. Jalankan: pip install groq")
            return

        if not effective_key or effective_key in ("your_groq_api_key_here", ""):
            logger.warning("GROQ_API_KEY tidak dikonfigurasi.")
            return

        try:
            self._client = Groq(api_key=effective_key)
            self.is_ready = True
            logger.info(f"Groq API berhasil diinisialisasi. Model: {self.model_name}")
        except Exception as e:
            logger.error(f"Gagal inisialisasi Groq API: {e}")

    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
    ) -> str:
        """Kirim prompt ke Groq dan terima respons teks."""
        if not self.is_ready or self._client is None:
            return self._fallback_response()

        messages = []
        if system_instruction:
            # Llama-3 pada Groq merespons sangat baik terhadap role 'system'
            messages.append({"role": "system", "content": system_instruction})
        
        messages.append({"role": "user", "content": prompt})

        try:
            chat_completion = self._client.chat.completions.create(
                messages=messages,
                model=self.model_name,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )
            
            if chat_completion.choices and len(chat_completion.choices) > 0:
                answer = chat_completion.choices[0].message.content
                return answer.strip() if answer else "Groq mengembalikan respons kosong."
            
            return "Groq tidak menghasilkan respons."
            
        except Exception as e:
            logger.error(f"Error saat generate Groq: {e}")
            err_msg = str(e).lower()
            if "rate limit" in err_msg or "429" in err_msg:
                return "⚠️ Rate limit Groq API tercapai. Tunggu beberapa saat lalu coba lagi."
            elif "authorization" in err_msg or "401" in err_msg:
                return "⚠️ Kunci GROQ_API_KEY kamu tidak valid."
            return self._fallback_response()

    def _fallback_response(self) -> str:
        return (
            "⚠️ Groq AI tidak bisa menghasilkan analisis saat ini.\n\n"
            "Kemungkinan penyebab:\n"
            "• GROQ_API_KEY belum dikonfigurasi di file `.env`\n"
            "• Quota harian/menit API habis\n"
            "• Koneksi internet terputus\n\n"
            "Silakan cek log aplikasi untuk detail error."
        )

    def test_connection(self) -> bool:
        """Uji koneksi ke Groq API."""
        test_response = self.generate("Jawab 'OK' jika kamu online.")
        return "⚠️" not in test_response
