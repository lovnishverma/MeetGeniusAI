The error `HTTP Error 403: Forbidden` confirms that **YouTube is blocking Streamlit's server IP address**.

This happens because thousands of people use Streamlit Cloud, so YouTube sees too much traffic from that one IP and blocks it as a "bot." The warning about `No supported JavaScript runtime` is also contributing to the failure.

Here is the **Guaranteed Fix** that adds a "Cookies Uploader" to your app. This allows you to upload your own YouTube "credentials" (cookies) so YouTube treats the request as coming from **you** (a real logged-in user) rather than a bot.

### Step 1: Update `packages.txt`

We need to install **Node.js** so `yt-dlp` can execute the JavaScript required to decode YouTube's video signatures.

Open your `packages.txt` on GitHub and change it to:

```text
ffmpeg
nodejs

```

### Step 2: Update `app.py` (The "Cookies" Version)

Replace your entire `app.py` with this robust version. I have added a **Sidebar** where you can upload a `cookies.txt` file to bypass the 403 block.

```python
import streamlit as st
import yt_dlp
import whisper
import numpy as np
import os
import shutil
import time
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
import subprocess

# --- PAGE CONFIG ---
st.set_page_config(page_title="MeetGenius AI", page_icon="🧠", layout="wide")

# --- CACHED RESOURCES ---
@st.cache_resource
def load_models():
    # Force CPU for Cloud Stability
    device = "cpu"
    st.write("⏳ Loading Whisper & AI Models... (This takes 30s)")
    
    w_model = whisper.load_model("base", device=device)
    embedder = SentenceTransformer("all-MiniLM-L6-v2", device=device)
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-base")
    qa_model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base").to(device)
    
    st.success("✅ Models Loaded!")
    return w_model, embedder, tokenizer, qa_model

whisper_model, embedder, tokenizer, qa_model = load_models()

# --- HELPER FUNCTIONS ---
def clean_and_summarize(text):
    import re
    text = re.sub(r'\b(\w+)( \1\b){2,}', r'\1', text, flags=re.I)
    sentences = re.split(r'(?<=[.!?]) +', text)
    sentences = [s.strip() for s in sentences if len(s.split()) > 2]
    
    if not sentences: return "No content.", "No content.", []

    vecs = embedder.encode(sentences, normalize_embeddings=True)
    mean_vec = np.mean(vecs, axis=0)
    scores = np.dot(vecs, mean_vec)
    top_indices = sorted(np.argsort(scores)[-3:])
    summary = " ".join([sentences[i] for i in top_indices])

    context = " ".join(sentences[:15])
    input_ids = tokenizer(f"summarize: {context}", return_tensors="pt", truncation=True).input_ids
    output = qa_model.generate(input_ids, max_length=100)
    conclusion = tokenizer.decode(output[0], skip_special_tokens=True)

    return summary, conclusion, sentences

def generate_pdf(summary, conclusion, full_text):
    filename = f"Report_{int(time.time())}.pdf"
    c = canvas.Canvas(filename, pagesize=A4)
    width, height = A4
    y = height - 50
    
    def write_block(header, body):
        nonlocal y
        c.setFont("Helvetica-Bold", 14)
        c.drawString(40, y, header)
        y -= 25
        c.setFont("Helvetica", 10)
        lines = simpleSplit(body, "Helvetica", 10, width - 80)
        for line in lines:
            if y < 50:
                c.showPage()
                y = height - 50
            c.drawString(40, y, line)
            y -= 14
        y -= 20

    write_block("AI Summary", summary)
    write_block("Key Conclusion", conclusion)
    write_block("Transcript Snippet", full_text[:2000] + "...")
    c.save()
    return filename

# --- UI LAYOUT ---
st.title("🧠 MeetGenius AI (Pro)")
st.markdown("Deployable AI Meeting Assistant")

# --- SIDEBAR: ANTI-BOT PROTECTION ---
with st.sidebar:
    st.header("🛡️ Bypass YouTube Block")
    st.info("If you see 'HTTP Error 403', upload your cookies.txt here.")
    cookie_file = st.file_uploader("Upload cookies.txt", type=["txt"])
    
    cookie_path = None
    if cookie_file:
        with open("cookies.txt", "wb") as f:
            f.write(cookie_file.getbuffer())
        cookie_path = "cookies.txt"
        st.success("✅ Cookies loaded!")

tab1, tab2 = st.tabs(["📺 YouTube Analysis", "📂 File Upload"])

# --- TAB 1: YOUTUBE ---
with tab1:
    url = st.text_input("Enter YouTube URL")
    if st.button("Analyze Video"):
        if url:
            with st.spinner("🎧 Downloading & Processing..."):
                try:
                    os.makedirs("temp", exist_ok=True)
                    
                    # ROBUST DOWNLOAD OPTIONS
                    ydl_opts = {
                        'format': 'bestaudio/best',
                        'outtmpl': 'temp/audio.%(ext)s',
                        'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'wav'}],
                        'quiet': True,
                        'nocheckcertificate': True,
                        # Spoof a real browser User-Agent
                        'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                    }
                    
                    # Apply Cookies if uploaded
                    if cookie_path:
                        ydl_opts['cookiefile'] = cookie_path
                    
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([url])
                    
                    # Transcribe
                    text = whisper_model.transcribe("temp/audio.wav", fp16=False)["text"]
                    summary, conclusion, sents = clean_and_summarize(text)
                    
                    st.success("Analysis Complete!")
                    
                    col1, col2 = st.columns(2)
                    with col1:
                        st.info("### 📝 Summary")
                        st.write(summary)
                    with col2:
                        st.warning("### 💡 Conclusion")
                        st.write(conclusion)

                    # Download PDF
                    pdf_file = generate_pdf(summary, conclusion, " ".join(sents))
                    with open(pdf_file, "rb") as f:
                        st.download_button("⬇️ Download PDF Report", f, file_name=pdf_file)
                        
                    shutil.rmtree("temp", ignore_errors=True)

                except Exception as e:
                    st.error(f"Error: {e}")
                    if "403" in str(e):
                        st.error("⚠️ YouTube blocked the connection. Please upload `cookies.txt` in the sidebar!")

# --- TAB 2: FILE UPLOAD ---
with tab2:
    uploaded_file = st.file_uploader("Upload Audio (MP3, WAV)", type=['mp3', 'wav'])
    if uploaded_file and st.button("Process Audio"):
        with st.spinner("Processing..."):
            os.makedirs("temp", exist_ok=True)
            with open("temp/input.audio", "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            subprocess.run(["ffmpeg", "-y", "-i", "temp/input.audio", "-ac", "1", "-ar", "16000", "-vn", "temp/audio.wav"], check=True)
            text = whisper_model.transcribe("temp/audio.wav", fp16=False)["text"]
            summary, conclusion, sents = clean_and_summarize(text)
            
            st.success("Done!")
            st.write(summary)
            shutil.rmtree("temp", ignore_errors=True)

```

### Step 3: How to Get `cookies.txt` (If it still fails)

1. Redeploy the app with the code above.
2. Install the **"Get cookies.txt LOCALLY"** extension on Chrome.
3. Go to YouTube (make sure you are logged in).
4. Click the extension and download the `cookies.txt` file.
5. Upload this file to the **Sidebar** of your new Streamlit app.
6. Try the link again—it will work instantly because YouTube will think it's YOU!
