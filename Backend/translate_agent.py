from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os
from pathlib import Path
import logging
import gc

# ---------------- LOGGING ----------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ---------------- CONFIG ----------------
logger.info("Running on CPU mode (Optimized for speed & RAM)")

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
_active_model_type = None  # Tracks "en" or "hi"
_tokenizer = None
_model = None

def _load_model(target_is_hindi: bool):
    """Loads only the required model to save RAM on CPU"""
    global _tokenizer, _model, _active_model_type
    
    required_type = "hi" if target_is_hindi else "en"
    
    if _active_model_type == required_type:
        return _tokenizer, _model

    # Clear memory before switching
    _tokenizer = None
    _model = None
    gc.collect()

    model_name = (
        "ai4bharat/indictrans2-indic-indic-dist-320M" if target_is_hindi 
        else "ai4bharat/indictrans2-indic-en-dist-200M"
    )

    logger.info(f"Loading {required_type.upper()} model...")
    
    try:
        # Optimization: low_cpu_mem_usage prevents RAM spikes during load
        _tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, token=hf_token
        )
        _model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name, 
            trust_remote_code=True, 
            token=hf_token,
            low_cpu_mem_usage=True 
        )
        _active_model_type = required_type
    except Exception as e:
        logger.error(f"Load error: {e}")
        
    return _tokenizer, _model

def translate(text: str, target_lang="English") -> str:
    """Translate Sanskrit to English or Hindi"""
    if not text or not text.strip():
        return ""

    is_hindi = target_lang.lower() == "hindi"
    tokenizer, model = _load_model(is_hindi)

    if tokenizer is None or model is None:
        return text

    src_lang = "san_Deva"
    tgt_lang = "hin_Deva" if is_hindi else "eng_Latn"

    try:
        # CRITICAL: Both tags required at start of string
        input_text = f"{src_lang} {tgt_lang} {text}"

        inputs = tokenizer(
            [input_text],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )

        with torch.no_grad():
            # num_beams=2 is the 'Sweet Spot' for CPU (Balanced speed/quality)
            outputs = model.generate(
                **inputs,
                num_beams=2,
                max_length=512,
                early_stopping=True
            )

        decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

        # Clean tags from the output
        final_text = decoded.replace(tgt_lang, "").replace(src_lang, "").strip()
        
        return final_text if final_text else text

    except Exception as e:
        logger.error(f"Translation error: {e}")
        return text
