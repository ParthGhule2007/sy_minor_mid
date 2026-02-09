# Multilingual Sanskrit Translation from Images

## Project Description

This project implements an end-to-end system for extracting Sanskrit text from images and translating it into English using optical character recognition (OCR) and transformer-based neural machine translation models.

The system integrates computer vision and natural language processing techniques to enable automated translation of Sanskrit text present in scanned documents or images.

---

## Objectives

- To extract Sanskrit (Devanagari) text from images
- To translate extracted Sanskrit text into English
- To design a modular backend–frontend architecture
- To demonstrate the application of OCR and transformer models in classical language processing

---

## System Architecture

The overall workflow of the system is as follows:

1. Image upload
2. OCR-based Sanskrit text extraction
3. Preprocessing of extracted text
4. Transformer-based Sanskrit to English translation
5. Display of translated output

---

## Technologies and Tools

- **Programming Language**: Python 3.11
- **OCR Engine**: Tesseract OCR
- **Translation Model**: IndicTrans2 (Transformer-based NMT)
- **Backend Framework**: FastAPI
- **Frontend Framework**: Streamlit
- **Libraries**:
  - HuggingFace Transformers
  - PyTorch
  - OpenCV
  - Pillow

---

## Features

- Extraction of Sanskrit text from printed images
- Transformer-based multilingual translation
- Web-based user interface for interaction
- REST API for backend processing
- Modular and extensible codebase

---

## Limitations

- Handwritten Sanskrit recognition is experimental and may produce inaccurate results
- OCR accuracy depends on image quality and text clarity
- Philosophical or poetic Sanskrit texts may require human interpretation for precise meaning

---

## Project Structure

```

Sy_Minor_Project_implementation/
│
├── Backend/
│   ├── main.py
│   ├── ocr_agent.py
│   ├── translate_agent.py
│   └── utils.py
│
├── frontend/
│   └── app.py
│
├── .env.example
├── requirements.txt
└── README.md

````

---

## Setup Instructions

### 1. Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate
````

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the backend server

```bash
uvicorn Backend.main:app --reload
```

### 4. Run the frontend application

```bash
streamlit run frontend/app.py
```

---

## Usage

1. Upload an image containing Sanskrit text
2. The system extracts the text using OCR
3. The extracted text is translated into English
4. The output is displayed on the web interface

---

## License

This project is licensed under the MIT License.

---

## Academic Context

This project is developed as part of an academic minor project to study the application of computer vision and transformer-based NLP models in classical language translation.

---

## Notes

* API tokens and environment variables are stored securely using `.env` files
* The repository uses a Python `.gitignore` to prevent committing unnecessary or sensitive files

---
