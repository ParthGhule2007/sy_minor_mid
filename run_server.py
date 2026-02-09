"""
Simple launcher script to run the FastAPI server correctly
Run this from the project root: python run_server.py
"""
import sys
import os

# Add the project root to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

if __name__ == "__main__":
    import uvicorn
    # Import and run the app
    from Backend.main import app
    
    uvicorn.run(app, host="127.0.0.1", port=8000)
