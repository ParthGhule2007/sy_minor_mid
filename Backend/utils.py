import json
import os
from datetime import datetime

HISTORY_FILE = "translation_history.json"

def clean_text(text):
    text = text.replace("\n", " ")
    text = " ".join(text.split())
    return text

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
