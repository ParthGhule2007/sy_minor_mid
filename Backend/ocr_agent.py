import pytesseract
import os
import cv2

pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\Program Files\Tesseract-OCR\tessdata"

def ocr_agent(image_path):
    # 1. Load image and convert to Grayscale
    img = cv2.imread(image_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 2. Apply Thresholding (OTSU) - makes text black and background white
    # This helps Tesseract "see" handwritten strokes better
    gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

    # 3. Use Page Segmentation Mode (PSM) 3 for better handwriting recognition
    # Also include both Sanskrit (san) and Hindi (hin) language models
    # Hindi helps with Devanagari script recognition
    custom_config = r'--oem 3 --psm 3 -l san+hin'
    
    text = pytesseract.image_to_string(gray, config=custom_config)
    return text.strip()
