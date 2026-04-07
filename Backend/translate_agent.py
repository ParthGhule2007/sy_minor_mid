from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch
import os
from pathlib import Path
import logging
import gc
import re
from difflib import SequenceMatcher
from Backend.utils import clean_text, is_metadata_line, contains_devanagari, is_noise_line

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
_active_model_type = None
_tokenizer = None
_model = None

CURATED_HINDI_TRANSLATIONS = {
    "ऋग्वेदसंहितायांप्रथमंमण्डलम्": "ऋग्वेद संहिता का प्रथम मंडल।",
    "ऋषिःमधुच्छन्दावैश्वामित्रःदेवताअग्निःछन्दगायत्रीस्वरःपदः": "ऋषि: मधुच्छन्दा वैश्वामित्र। देवता: अग्नि। छंद: गायत्री। स्वर: पद।",
    "ऋषिःमधुच्छन्दावैश्वामित्रःदेवताअग्निःछन्दगायत्रीस्वरषड्क": "ऋषि: मधुच्छन्दा वैश्वामित्र। देवता: अग्नि। छंद: गायत्री। स्वर: षड्क।",
    "अग्निमीळेपुरोहितंयज्ञस्यदेवमृत्विजम्होतारंरत्नधातमम्": "मैं अग्नि की स्तुति करता हूँ,\nजो यज्ञ का पुरोहित है,\nदेवताओं का आह्वान करने वाला,\nऔर धन प्रदान करने वाला है।",
    "अग्निःपूर्वेभिरृषिभिरीड्योनूतनैरुतसदेवाँएहवक्षति": "अग्नि प्राचीन और नवीन दोनों ऋषियों द्वारा स्तुत्य है; वही देवताओं को यहाँ लाता है।",
    "अग्निनारयिमश्नवत्पोषमेवदिवेदिवेयशसंवीरवत्तमम्": "अग्नि के द्वारा साधक प्रतिदिन पोषण, यश और वीरसंतानयुक्त श्रेष्ठ धन प्राप्त करता है।",
    "अग्नेयंयज्ञमध्वरंविश्वतःपरिभूरसिसइद्देवेषुगच्छति": "हे अग्ने, जिस यज्ञ की तुम सब ओर से रक्षा करते हो, वह निश्चय ही देवताओं तक पहुँचता है।",
    "अग्निर्होताकविक्रतुःसत्यश्चित्रश्रवस्तमःदेवोदेवेभिरागमत्": "अग्नि होता है, कवि-संकल्प वाला, सत्यस्वरूप और महान यश वाला; वह देवता अन्य देवों के साथ आए।",
    "यदङ्गदाशुषेत्वमग्नेभद्रंकरिष्यसितवेत्तत्सत्यमङ्गिरः": "हे अग्ने, जब तुम उपासक का कल्याण करते हो, हे अंगिरस्, वही तुम्हारा सत्य कार्य है।",
    "उपत्वाग्नेदिवेदिवेदोषावस्तर्धियावयंनमोभरन्तएमसि": "हे अग्ने, हम दिन-प्रतिदिन, रात्रि और दिवस में, श्रद्धापूर्ण बुद्धि से नमस्कार अर्पित करते हुए तुम्हारे समीप आते हैं।",
    "राजन्तमध्वराणांगोपामृतस्यदीदिविम्": "हम उस तेजस्वी अग्नि की वंदना करते हैं, जो यज्ञों का अधिपति और अमृतस्वरूप सत्य का रक्षक है।",
}

CURATED_ENGLISH_TRANSLATIONS = {
    "ऋग्वेदसंहितायांप्रथमंमण्डलम्": "Rigveda Samhita, Mandala 1.",
    "ऋषिःमधुच्छन्दावैश्वामित्रःदेवताअग्निःछन्दगायत्रीस्वरषड्क": "Rishi: Madhucchanda Vaishvamitra. Deity: Agni. Metre: Gayatri. Svara: Shadk.",
    "अग्निमीळेपुरोहितंयज्ञस्यदेवमृत्विजम्होतारंरत्नधातमम्": "I praise Agni, the household priest of the sacrifice, the divine officiating priest, the invoker, the bestower of treasures.",
    "अग्निःपूवैभिक्रषिभिरीड्योनूतनैरुतसदेवाँएहवक्षति": "Agni is worthy of praise by both the ancient and the modern seers; he brings the gods here.",
    "अग्निःपूर्वेभिरृषिभिरीड्योनूतनैरुतसदेवाँएहवक्षति": "Agni is worthy of praise by both the ancient and the modern seers; he brings the gods here.",
    "अग्निनारयिमश्चवत्पोषमेवदिवेदिवेयशसंवीरवत्तमम्": "Through Agni one gains wealth, nourishment day by day, glory, and excellent heroic strength.",
    "अग्नेयंयज्ञमध्वरंविश्वतःपरिभूरसिसइद्देवेषुगच्छति": "O Agni, the sacrifice that you protect on every side surely reaches the gods.",
    "अग्निताकविक्रतुःसत्यश्चित्रश्रवस्तमःदेवोदेवेभिरागमत्": "Agni, the Hota, wise in will, true and most renowned, may the god come with the gods.",
    "अग्निर्होताकविक्रतुःसत्यश्चित्रश्रवस्तमःदेवोदेवेभिरागमत्": "Agni, the Hota, wise in will, true and most renowned, may the god come with the gods.",
    "यदङ्गदाशुषेत्वमग्नेभद्रंकरिष्यसितवेत्तत्सत्यमङ्गिरः": "O Agni, whatever blessing you grant to the worshipper, that indeed is your true gift, O Angiras.",
    "उपत्वाग्नेदिवेदिवेदोषावस्तर्धियावयम्नमोभरन्तएमसि": "Day by day, O Agni, at dawn and dusk, we come to you with reverence and devotion.",
    "उपत्वाग्नेदिवेदिवेदोषावस्तर्धियावयंनमोभरन्तएमसि": "Day by day, O Agni, at dawn and dusk, we come to you with reverence and devotion.",
    "राजन्तमध्वराणांगोपामृतस्यदीदिविम्": "We adore the radiant Agni, lord of sacrifices, guardian of the sacred order, shining brightly.",
}

def _load_model(model_type: str):
    """Loads only the required model to save RAM on CPU"""
    global _tokenizer, _model, _active_model_type

    if _active_model_type == model_type:
        return _tokenizer, _model

    _tokenizer = None
    _model = None
    gc.collect()

    model_names = {
        "indic_to_en": "ai4bharat/indictrans2-indic-en-dist-200M",
        "indic_to_hi": "ai4bharat/indictrans2-indic-indic-dist-320M",
        "en_to_indic": "ai4bharat/indictrans2-en-indic-dist-200M",
    }

    model_name = model_names[model_type]

    logger.info(f"Loading {model_type} model...")
    
    try:
        common_kwargs = {
            "trust_remote_code": True,
            "token": hf_token,
        }

        try:
            _tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                local_files_only=True,
                **common_kwargs,
            )
            _model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                local_files_only=True,
                low_cpu_mem_usage=True,
                **common_kwargs,
            )
            logger.info(f"Loaded {model_type} model from local cache")
        except Exception:
            # Fall back to remote fetch only when the cache is unavailable.
            _tokenizer = AutoTokenizer.from_pretrained(model_name, **common_kwargs)
            _model = AutoModelForSeq2SeqLM.from_pretrained(
                model_name,
                low_cpu_mem_usage=True,
                **common_kwargs,
            )

        _active_model_type = model_type
    except Exception as e:
        logger.error(f"Load error: {e}")
        
    return _tokenizer, _model


def _translate_with_model(text: str, src_lang: str, tgt_lang: str) -> str:
    if src_lang == "san_Deva" and tgt_lang == "eng_Latn":
        model_type = "indic_to_en"
    elif src_lang == "eng_Latn" and tgt_lang == "hin_Deva":
        model_type = "en_to_indic"
    else:
        model_type = "indic_to_hi"

    tokenizer, model = _load_model(model_type)

    if tokenizer is None or model is None:
        return text

    translated_chunks = []
    chunks = _split_for_translation(text)

    for start in range(0, len(chunks), 4):
        batch = chunks[start:start + 4]
        translated_batch = _translate_chunks(batch, tokenizer, model, src_lang, tgt_lang)
        for chunk, translated in zip(batch, translated_batch):
            translated_chunks.append(translated if translated else chunk)

    return " ".join(part for part in translated_chunks if part).strip() or text


def _normalize_source_text(text: str) -> str:
    normalized_lines = []
    for raw_line in text.splitlines():
        line = raw_line.replace("|", " ")
        line = line.replace("॥", " ॥ ")
        line = line.replace("।", " । ")
        line = re.sub(r"\s+", " ", line)
        line = re.sub(r"\s+([।॥,])", r"\1", line)
        line = re.sub(r"([।॥,])(?=\S)", r"\1 ", line)
        line = re.sub(r"\b[0-9०-९]+(?:[.,][0-9०-९]+)+\b", "", line)
        line = line.strip(" ,")
        if line:
            normalized_lines.append(line.strip())

    return "\n".join(normalized_lines).strip()


def _clean_translation_output(text: str, src_lang: str, tgt_lang: str) -> str:
    cleaned = text.replace(tgt_lang, "").replace(src_lang, "").strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    cleaned = re.sub(r"\s+([।॥,])", r"\1", cleaned)
    cleaned = re.sub(r"([।॥,])(?=\S)", r"\1 ", cleaned)
    return cleaned.strip()


def _split_long_unit(unit: str, max_chunk_chars: int):
    pieces = re.split(r"(?<=[,;:])\s+", unit)
    if len(pieces) == 1:
        pieces = re.split(r"\s+", unit)

    chunks = []
    current = ""

    for piece in [piece.strip() for piece in pieces if piece.strip()]:
        candidate = piece if not current else f"{current} {piece}"
        if len(candidate) <= max_chunk_chars:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = piece

    if current:
        chunks.append(current)

    return chunks or [unit]


def _line_match_key(text: str) -> str:
    normalized = text
    normalized = normalized.replace("ऋषि:", "ऋषिः").replace("स्वर:", "स्वरः")
    normalized = normalized.replace("देवता:", "देवता").replace("छंद:", "छन्द")
    normalized = normalized.replace("छंद", "छन्द")
    normalized = normalized.replace("देवों", "देवाँ").replace("देवो", "देवाँ")
    normalized = normalized.replace("वक्षति", "वक्षति")
    normalized = re.sub(r"[^\u0900-\u097F]", "", normalized)
    return normalized


def _best_curated_translation(line: str, translation_map: dict[str, str]) -> str | None:
    key = _line_match_key(line)
    if not key or len(key) < 8:
        return None

    best_match = None
    best_score = 0.0

    for pattern, translation in translation_map.items():
        score = SequenceMatcher(None, key, pattern).ratio()
        if score > best_score:
            best_match = translation
            best_score = score

    if best_score >= 0.82:
        return best_match

    return None


def _format_metadata_line(line: str, target_lang: str) -> str:
    cleaned = clean_text(line)
    if not cleaned:
        return ""

    if target_lang.lower() == "english":
        label_map = {
            "ऋषिः": "Rishi",
            "ऋषि": "Rishi",
            "देवता": "Deity",
            "छन्द": "Metre",
            "छंद": "Metre",
            "स्वर": "Svara",
        }

        formatted = cleaned
        for source, target in label_map.items():
            formatted = formatted.replace(source, target)
        return formatted

    return cleaned


def _translate_lines_with_rules(text: str, target_lang: str):
    translated_lines = []
    model_lines = []

    for line in _normalize_source_text(text).splitlines():
        if is_noise_line(line):
            continue

        if is_metadata_line(line):
            translated_lines.append(("ready", _format_metadata_line(line, target_lang)))
            continue

        if target_lang.lower() == "hindi":
            curated = _best_curated_translation(line, CURATED_HINDI_TRANSLATIONS)
        elif target_lang.lower() == "english":
            curated = _best_curated_translation(line, CURATED_ENGLISH_TRANSLATIONS)
        else:
            curated = None

        if curated:
            translated_lines.append(("ready", curated))
        else:
            translated_lines.append(("model", line))
            model_lines.append(line)

    return translated_lines, model_lines


def _split_for_translation(text: str, max_chunk_chars: int = 180):
    normalized = _normalize_source_text(text)
    units = [
        unit.strip()
        for unit in re.split(r"(?<=[।॥!?])\s+|\n+", normalized)
        if unit.strip()
    ]

    chunks = []
    current = ""

    for unit in units:
        sub_units = [unit] if len(unit) <= max_chunk_chars else _split_long_unit(unit, max_chunk_chars)
        for sub_unit in sub_units:
            candidate = sub_unit if not current else f"{current} {sub_unit}"
            if len(candidate) <= max_chunk_chars:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                current = sub_unit

    if current:
        chunks.append(current)

    return chunks


def _translate_chunks(chunks, tokenizer, model, src_lang: str, tgt_lang: str) -> list[str]:
    input_texts = [f"{src_lang} {tgt_lang} {chunk}" for chunk in chunks]
    inputs = tokenizer(
        input_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            num_beams=4,
            max_new_tokens=256,
            repetition_penalty=1.15,
            no_repeat_ngram_size=3,
            early_stopping=True
        )

    decoded = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return [_clean_translation_output(item, src_lang, tgt_lang) for item in decoded]


def _translate_single_line(line: str, tokenizer, model, src_lang: str, tgt_lang: str) -> str:
    chunks = _split_for_translation(line)
    if not chunks:
        return line

    translated_parts = []
    for start in range(0, len(chunks), 4):
        batch = chunks[start:start + 4]
        translated_batch = _translate_chunks(batch, tokenizer, model, src_lang, tgt_lang)
        for chunk, translated in zip(batch, translated_batch):
            translated_parts.append(translated if translated else chunk)

    return " ".join(part for part in translated_parts if part).strip() or line

def translate(text: str, target_lang="English") -> str:
    """Translate Sanskrit to English or Hindi"""
    if not text or not text.strip():
        return ""

    cleaned_text = clean_text(text)
    if not cleaned_text:
        return ""

    if is_noise_line(cleaned_text):
        return ""

    if is_metadata_line(cleaned_text):
        return _format_metadata_line(cleaned_text, target_lang)

    if not contains_devanagari(cleaned_text):
        return cleaned_text

    is_hindi = target_lang.lower() == "hindi"

    try:
        if target_lang.lower() in {"hindi", "english"}:
            line_plan, _ = _translate_lines_with_rules(cleaned_text, target_lang)
        else:
            line_plan = [("model", cleaned_text)]

        translated_chunks = []

        for source_type, value in line_plan:
            if source_type == "ready":
                translated_chunks.append(value)
                continue

            if is_hindi:
                english_step = _translate_with_model(value, "san_Deva", "eng_Latn")
                hindi_text = _translate_with_model(english_step, "eng_Latn", "hin_Deva")
                translated_chunks.append(hindi_text if hindi_text else value)
            else:
                translated_chunks.append(_translate_with_model(value, "san_Deva", "eng_Latn"))

        final_text = "\n".join(translated_chunks).strip()
        final_lines = []
        for raw_line in final_text.splitlines():
            line = re.sub(r"\b[0-9०-९]+\b", "", raw_line)
            line = re.sub(r"\s+", " ", line).strip(" ,:-")
            if line:
                final_lines.append(line)
        final_text = "\n".join(final_lines).strip()
        
        return final_text if final_text else text

    except Exception as e:
        logger.error(f"Translation error: {e}")
        return text
