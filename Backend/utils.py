import json
import os
import re
from datetime import datetime

HISTORY_FILE = "translation_history.json"

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
VERSE_NUMBER_PATTERN = re.compile(r"\b[0-9०-९]+(?:[.,][0-9०-९]+)+\b")
STANDALONE_DIGIT_PATTERN = re.compile(r"\b[0-9०-९]+\b")
NON_DEVANAGARI_ALLOWED_PATTERN = re.compile(r"[^\u0900-\u097F\s।॥,:-]")
MULTISPACE_PATTERN = re.compile(r"\s+")
METADATA_PATTERN = re.compile(r"(ऋषि|देवता|छंद|छन्द)")
OCR_CORRECTIONS = {
    "रत्रधातमम्": "रत्नधातमम्",
    "पूवैभिक्रषिभिरीड्यो": "पूर्वेभिरृषिभिरीड्यः",
    "पूवैभिक्रषिभिरीड्यः": "पूर्वेभिरृषिभिरीड्यः",
    "अभ्रिमीठे": "अग्निमीळे",
    "अभ्रिमीठे": "अग्निमीळे",
    "अग्निता": "अग्निर्होता",
    "एह": "इह",
}

def clean_text(text):
    cleaned_lines = []

    for raw_line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = raw_line.replace("।।", "॥")
        line = VERSE_NUMBER_PATTERN.sub(" ", line)
        line = STANDALONE_DIGIT_PATTERN.sub(" ", line)
        line = NON_DEVANAGARI_ALLOWED_PATTERN.sub(" ", line)
        line = MULTISPACE_PATTERN.sub(" ", line)
        line = re.sub(r"\s+([।॥,:-])", r"\1", line)
        line = re.sub(r"([।॥,:-])(?=\S)", r"\1 ", line)
        for source, target in OCR_CORRECTIONS.items():
            line = line.replace(source, target)
        line = line.strip(" -,:")
        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def contains_devanagari(text: str) -> bool:
    return bool(DEVANAGARI_PATTERN.search(text or ""))


def devanagari_char_count(text: str) -> int:
    return len(DEVANAGARI_PATTERN.findall(text or ""))


def is_metadata_line(line: str) -> bool:
    return bool(METADATA_PATTERN.search(line or ""))


def is_noise_line(line: str) -> bool:
    stripped = (line or "").strip()
    if not stripped:
        return True

    if re.fullmatch(r"[।॥\s]+", stripped):
        return True

    if devanagari_char_count(stripped) < 4 and not is_metadata_line(stripped):
        return True

    return False


def split_text_for_translation(text: str) -> list[str]:
    segments = []
    pending_verse_parts = []

    def flush_pending():
        nonlocal pending_verse_parts
        if pending_verse_parts:
            segments.append(" ".join(pending_verse_parts).strip())
            pending_verse_parts = []

    for line in text.splitlines():
        stripped_line = line.strip()
        if not stripped_line:
            continue

        if is_noise_line(stripped_line):
            continue

        if is_metadata_line(stripped_line):
            flush_pending()
            segments.append(stripped_line)
            continue

        parts = [part.strip() for part in re.split(r"[।॥]+", stripped_line) if part.strip()]
        if parts:
            for part in parts:
                if is_noise_line(part):
                    continue
                pending_verse_parts.append(part)
                if len(pending_verse_parts) == 2:
                    flush_pending()
        else:
            pending_verse_parts.append(stripped_line)
            if len(pending_verse_parts) == 2:
                flush_pending()

    flush_pending()

    return segments

def save_to_history(original, translated, target_lang):
    history = load_history()
    
    new_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "original": original.strip(),
        "translated": translated.strip(),
        "target_lang": target_lang
    }
    
    # Keep the most recent 10 entries
    history.insert(0, new_entry)
    history = history[:10]
    
    with open(HISTORY_FILE, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)

def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    with open(HISTORY_FILE, "r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except:
            return []
