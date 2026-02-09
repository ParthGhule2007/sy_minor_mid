from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from Backend.ocr_agent import ocr_agent
from Backend.translate_agent import translate
from Backend.utils import clean_text, save_to_history, load_history
import os
import logging
#test commit

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI()

@app.post("/process")
async def process_sanskrit(file: UploadFile = File(...), lang: str = Form("English")):
    """Process uploaded image: extract Sanskrit text and translate it"""
    temp_path = f"temp_{file.filename}"
    try:
        # Save the uploaded file temporarily
        with open(temp_path, "wb") as f:
            f.write(await file.read())
        
        logger.info(f"Processing file: {file.filename} for language: {lang}")
        
        try:
            # 2. Extract Sanskrit text from the image using OCR
            raw_text = ocr_agent(temp_path)
            raw_text = clean_text(raw_text)
            
            logger.info(f"OCR extracted text: {raw_text[:50]}...")
            
            if not raw_text.strip():
                raise HTTPException(status_code=400, detail="No text detected in the image.")

            # 3. Translate the recognized text
            translated_text = translate(raw_text, target_lang=lang)
            logger.info(f"Translation completed")

            # 4. Save to history
            save_to_history(raw_text, translated_text, lang)

            return {
                "recognized_sanskrit": raw_text,
                "translated_text": translated_text
            }
        
        except HTTPException:
            raise
        except Exception as e:
            logger.error(f"Error processing request: {str(e)}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)[:80]}")
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Unexpected error in /process endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Server error: {str(e)[:80]}")
    
    finally:
        # Clean up temp file
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e:
                logger.warning(f"Could not delete temp file {temp_path}: {e}")

@app.get("/history")
async def get_history():
    return load_history()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
