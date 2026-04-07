import os
import re

import cv2
import pytesseract

pytesseract.pytesseract.tesseract_cmd = r"C:\\Program Files\\Tesseract-OCR\\tesseract.exe"
os.environ["TESSDATA_PREFIX"] = r"C:\\Program Files\\Tesseract-OCR\\tessdata"


def _upscale(image, factor=2):
    return cv2.resize(image, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def _preprocess_variants(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, None, 15, 7, 21)
    enlarged = _upscale(gray, factor=2)

    otsu = cv2.threshold(enlarged, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    adaptive = cv2.adaptiveThreshold(
        enlarged,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11,
    )

    return [enlarged, otsu, adaptive]


def _ocr_score(image, config):
    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=pytesseract.Output.DICT,
    )
    words = []
    confidences = []
    for text, conf in zip(data["text"], data["conf"]):
        token = (text or "").strip()
        if not token:
            continue
        words.append(token)
        try:
            conf_value = float(conf)
        except (TypeError, ValueError):
            conf_value = -1
        if conf_value >= 0:
            confidences.append(conf_value)

    text = " ".join(words).strip()
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0
    devanagari_chars = len(re.findall(r"[\u0900-\u097F]", text))
    return text, (avg_conf + devanagari_chars)


def _extract_text_with_layout(image, config):
    data = pytesseract.image_to_data(
        image,
        config=config,
        output_type=pytesseract.Output.DICT,
    )

    lines = {}
    order = []

    total_items = len(data["text"])
    for idx in range(total_items):
        token = (data["text"][idx] or "").strip()
        if not token:
            continue

        key = (
            data["block_num"][idx],
            data["par_num"][idx],
            data["line_num"][idx],
        )
        if key not in lines:
            lines[key] = []
            order.append(key)

        lines[key].append((data["left"][idx], token))

    output_lines = []
    for key in order:
        line_tokens = [token for _, token in sorted(lines[key], key=lambda item: item[0])]
        line = " ".join(line_tokens).strip()
        if line:
            output_lines.append(line)

    return "\n".join(output_lines).strip()


def _extract_best_text(image):
    configs = [
        r"--oem 3 --psm 6 -l san+hin preserve_interword_spaces=1",
        r"--oem 3 --psm 4 -l san+hin preserve_interword_spaces=1",
        r"--oem 3 --psm 11 -l san+hin preserve_interword_spaces=1",
        r"--oem 1 --psm 6 -l san+hin preserve_interword_spaces=1",
    ]

    best_text = ""
    best_score = -1

    for variant in _preprocess_variants(image):
        for config in configs:
            text, score = _ocr_score(variant, config)
            structured_text = _extract_text_with_layout(variant, config)
            candidate_text = structured_text if structured_text.strip() else text
            if score > best_score and candidate_text.strip():
                best_text = candidate_text
                best_score = score

    if best_text:
        return best_text

    # Fallback keeps line structure if confidence-based extraction fails.
    return pytesseract.image_to_string(
        image,
        config=r"--oem 3 --psm 6 -l san+hin preserve_interword_spaces=1",
    ).strip()


def ocr_agent(image_path):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Unable to read image: {image_path}")

    return _extract_best_text(image)
