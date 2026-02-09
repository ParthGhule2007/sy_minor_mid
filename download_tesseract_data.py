"""
Script to download required Tesseract language data files (San and Hindi)
Run this once to set up Sanskrit and Hindi OCR support
"""

import requests
import os
from pathlib import Path

# Tesseract installation path
TESSDATA_PATH = r"C:\Program Files\Tesseract-OCR\tessdata"

# Language files to download
LANGUAGES = {
    "san": "Sanskrit",
    "hin": "Hindi"
}

# GitHub raw content URL for Tesseract language models
BASE_URL = "https://raw.githubusercontent.com/tesseract-ocr/tessdata/main/"

def download_language_file(lang_code):
    """Download a language traineddata file"""
    filename = f"{lang_code}.traineddata"
    filepath = os.path.join(TESSDATA_PATH, filename)
    
    # Check if file already exists
    if os.path.exists(filepath):
        print(f"✓ {LANGUAGES[lang_code]} ({lang_code}.traineddata) already exists")
        return True
    
    url = BASE_URL + filename
    print(f"Downloading {LANGUAGES[lang_code]} ({filename})...")
    
    try:
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        
        # Ensure directory exists
        os.makedirs(TESSDATA_PATH, exist_ok=True)
        
        # Write file
        with open(filepath, 'wb') as f:
            f.write(response.content)
        
        file_size = os.path.getsize(filepath) / (1024 * 1024)  # Convert to MB
        print(f"✓ Successfully downloaded {filename} ({file_size:.2f} MB)")
        return True
        
    except requests.exceptions.RequestException as e:
        print(f"✗ Error downloading {filename}: {e}")
        return False
    except PermissionError:
        print(f"\n✗ Permission denied: Cannot write to {TESSDATA_PATH}")
        print("Please run this script as Administrator (right-click PowerShell → Run as Administrator)")
        return False
    except Exception as e:
        print(f"✗ Error saving {filename}: {e}")
        return False

def main():
    global TESSDATA_PATH
    
    print("=" * 60)
    print("Tesseract Language Data Downloader")
    print("=" * 60)
    print(f"Target directory: {TESSDATA_PATH}\n")
    
    # Check if Tesseract is installed
    if not os.path.exists(TESSDATA_PATH):
        print(f"⚠ Warning: Tesseract path not found at {TESSDATA_PATH}")
        print("Tesseract may not be installed or installed in a different location.\n")
        custom_path = input("Enter the path to your tessdata folder (or press Enter to continue): ").strip()
        if custom_path:
            TESSDATA_PATH = custom_path
    
    # Download each language
    success_count = 0
    for lang_code in LANGUAGES:
        if download_language_file(lang_code):
            success_count += 1
    
    print("\n" + "=" * 60)
    print(f"Downloaded {success_count}/{len(LANGUAGES)} language files")
    print("=" * 60)
    
    if success_count == len(LANGUAGES):
        print("\n✓ All language files downloaded successfully!")
        print("You can now use Sanskrit OCR with improved handwriting recognition.")
    else:
        print("\n✗ Some downloads failed. Please check your internet connection and try again.")

if __name__ == "__main__":
    main()
