import streamlit as st
import requests

REQUEST_TIMEOUT_SECONDS = 180

st.set_page_config(page_title="Sanskrit OCR & Translation", layout="wide")
st.title("Sanskrit OCR & Translation System")

# --- Sidebar for History ---
st.sidebar.header("📜 Recent Translations")
if st.sidebar.button("Refresh History"):
    try:
        response = requests.get("http://127.0.0.1:8000/history", timeout=5)
        history = response.json()
        if history:
            for idx, item in enumerate(history):
                st.sidebar.markdown(f"**{item['timestamp']}**")
                st.sidebar.text(f"SA: {item['original'][:40]}...")
                st.sidebar.text(f"{item['target_lang'][:2].upper()}: {item['translated'][:40]}...")
                st.sidebar.divider()
        else:
            st.sidebar.info("No history yet.")
    except requests.exceptions.ConnectionError:
        st.sidebar.error("Could not connect to server. Is it running on http://127.0.0.1:8000?")
    except Exception as e:
        st.sidebar.error(f"Error loading history: {str(e)[:60]}")

# --- Main UI for Upload ---
st.subheader("Upload & Translate")
col1, col2 = st.columns(2)

with col1:
    image = st.file_uploader("Upload Handwritten Sanskrit Image")

with col2:
    lang = st.selectbox("Translate to", ["English", "Hindi"])

if st.button("Translate", key="translate_btn"):
    if not image:
        st.warning("Please upload an image first.")
    else:
        with st.spinner("Processing image..."):
            try:
                files = {"file": image}
                data_form = {"lang": lang}

                # Set a reasonable timeout
                res = requests.post(
                    "http://127.0.0.1:8000/process",
                    files=files,
                    data=data_form,
                    timeout=(10, REQUEST_TIMEOUT_SECONDS)
                )
                
                if res.status_code == 200:
                    data = res.json()
                    st.subheader("Sanskrit Text (OCR)")
                    st.text_area(
                        "Recognized Sanskrit",
                        data["recognized_sanskrit"],
                        height=260,
                        disabled=True
                    )

                    st.subheader(f"Translation to {lang}")
                    st.text_area(
                        f"Translation ({lang})",
                        data["translated_text"],
                        height=220,
                        disabled=True
                    )
                elif res.status_code == 400:
                    st.error(f"Bad request: {res.json().get('detail', res.text)}")
                elif res.status_code == 500:
                    st.error(f"Server error: {res.json().get('detail', res.text)}")
                else:
                    st.error(f"Unexpected error {res.status_code}: {res.text}")
            
            except requests.exceptions.Timeout:
                st.error(
                    f"Request timed out after {REQUEST_TIMEOUT_SECONDS} seconds. "
                    "Long Hindi translations can take longer on CPU, so please try again after the backend finishes or increase the timeout further."
                )
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to server at http://127.0.0.1:8000. Is the FastAPI server running?")
                st.info("Start the server with: python run_server.py")
            except Exception as e:
                st.error(f"Error: {str(e)[:100]}")
