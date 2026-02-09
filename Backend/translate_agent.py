from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os
from pathlib import Path
import logging

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- CONFIG ----------------
# IndicTransToolkit disabled (Windows-safe fallback)
HAS_INDIC_TOOLKIT = False
IndicProcessor = None
logger.info("Using fallback preprocessing with num_beams=5 (Windows-safe)")

# ---------------- ENV ----------------
env_file = Path(__file__).parent.parent / ".env"
if env_file.exists():
    with open(env_file) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ[k.strip()] = v.strip().strip('"').strip("'")

hf_token = os.getenv("HF_TOKEN")

# ---------------- MODEL CACHE ----------------
_models = {}
_models_loaded = False
_load_error = None


def _load_models():
    """Load IndicTrans2 Sanskrit → English model once"""
    global _models_loaded, _load_error

    if _models_loaded:
        return _models

    logger.info("Attempting to load translation models...")

    try:
        model_name = "ai4bharat/indictrans2-indic-en-dist-200M"

        _models["tokenizer_sa_en"] = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token
        )

        _models["model_sa_en"] = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            trust_remote_code=True,
            token=hf_token
        )

        logger.info("Sanskrit-English model loaded successfully")
        _models_loaded = True

    except Exception as e:
        _load_error = str(e)
        logger.error(f"Failed to load Sanskrit-English model: {_load_error}")
        _models["tokenizer_sa_en"] = None
        _models["model_sa_en"] = None

    return _models


def translate(text: str, target_lang="English") -> str:
    """Translate Sanskrit text to English using IndicTrans2"""

    if not text or not text.strip():
        return ""

    models = _load_models()

    tokenizer = models.get("tokenizer_sa_en")
    model = models.get("model_sa_en")

    if tokenizer is None or model is None:
        logger.warning("Model not available, returning original text")
        return text

    src_lang = "san_Deva"
    tgt_lang = "eng_Latn"

    try:
        logger.info(f"Translating: {text[:50]}...")

        # 🔴 CRITICAL FIX: BOTH language tags REQUIRED
        input_text = f"{src_lang} {tgt_lang} {text}"

        inputs = tokenizer(
            [input_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                num_beams=5,
                max_length=512,
                early_stopping=True
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

        # Clean any leftover tags
        decoded = (
            decoded.replace("eng_Latn", "")
            .replace("san_Deva", "")
            .strip()
        )

        logger.info(f"Translation successful: {decoded[:50]}...")
        return decoded if decoded else text

    except Exception as e:
        logger.error(f"Translation error: {e}")
        return text
