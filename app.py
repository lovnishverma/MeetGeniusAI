import streamlit as st
import yt_dlp
import whisper
import numpy as np
import os
import shutil
import time
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from docx import Document
from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
import subprocess

# --- PAGE CONFIG ---
st.set_page_config(page_title="MeetGenius AI", page_icon="🧠", layout="wide")

# --- CACHED RESOURCES (Loads only once) ---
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
def extract_audio(input_path, output_path):
    # Streamlit Cloud has FFmpeg installed via packages.txt
    subprocess.run(["ffmpeg", "-y", "-i", input_path, "-ac", "1", "-ar", "16000", "-vn", output_path], check=True)

def transcribe(path):
    result = whisper_model.transcribe(path, fp16=False)
    return result["text"]

def clean_and_summarize(text):
    # 1. Clean Text
    import re
    text = re.sub(r'\b(\w+)( \1\b){2,}', r'\1', text, flags=re.I)
    sentences = re.split(r'(?<=[.!?]) +', text)
    sentences = [s.strip() for s in sentences if len(s.split()) > 2]
    
    if not sentences: return "No content.", "No content.", []

    # 2. Extractive Summary (Top 3 sentences)
    vecs = embedder.encode(sentences, normalize_embeddings=True)
    mean_vec = np.mean(vecs, axis=0)
    scores = np.dot(vecs, mean_vec)
    # Get top 3 indices sorted by time
    top_indices = sorted(np.argsort(scores)[-3:])
    summary = " ".join([sentences[i] for i in top_indices])

    # 3. Abstractive Conclusion
    context = " ".join(sentences[:15])
    input_ids = tokenizer(f"summarize: {context}", return_tensors="pt", truncation=True).input_ids
    output = qa_model.generate(input_ids, max_length=100)
    conclusion = tokenizer.decode(output[0], skip_special_tokens=True)

    return summary, conclusion, sentences

def generate_pdf(summary, conclusion, full_text):
    filename = "MeetGenius_Report.pdf"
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
    write_block("Transcript Snippet", full_text[:2000] + "...") # Limit PDF size
    c.save()
    return filename

# --- UI LAYOUT ---
st.title("🧠 MeetGenius AI")
st.markdown("Deployable AI Meeting Assistant (YouTube & Audio Support)")

tab1, tab2 = st.tabs(["📺 YouTube Analysis", "📂 File Upload"])

# --- TAB 1: YOUTUBE ---
with tab1:
    url = st.text_input("Enter YouTube URL")
    if st.button("Analyze Video"):
        if url:
            with st.spinner("🎧 Downloading & Processing... (This may take a few minutes on CPU)"):
                try:
                    # Create temp dir
                    os.makedirs("temp", exist_ok=True)
                    
                    # Download
                    ydl_opts = {
                        'format': 'bestaudio/best',
                        'outtmpl': 'temp/audio.%(ext)s',
                        'postprocessors': [{'key': 'FFmpegExtractAudio','preferredcodec': 'wav'}],
                        'quiet': True,
                    }
                    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                        ydl.download([url])
                    
                    # Transcribe
                    text = transcribe("temp/audio.wav")
                    summary, conclusion, sents = clean_and_summarize(text)
                    
                    # Display
                    st.success("Analysis Complete!")
                    col1, col2 = st.columns(2)
                    with col1:
                        st.info("### 📝 Summary")
                        st.write(summary)
                    with col2:
                        st.warning("### 💡 Conclusion")
                        st.write(conclusion)
                        
                    with st.expander("Read Full Transcript"):
                        st.write(" ".join(sents))

                    # PDF Download
                    pdf_file = generate_pdf(summary, conclusion, " ".join(sents))
                    with open(pdf_file, "rb") as f:
                        st.download_button("⬇️ Download PDF Report", f, file_name=pdf_file)
                        
                    # Cleanup
                    shutil.rmtree("temp", ignore_errors=True)

                except Exception as e:
                    st.error(f"Error: {e}")

# --- TAB 2: FILE UPLOAD ---
with tab2:
    uploaded_file = st.file_uploader("Upload Audio (MP3, WAV, M4A)", type=['mp3', 'wav', 'm4a'])
    if uploaded_file:
        if st.button("Process Audio File"):
            with st.spinner("Processing..."):
                os.makedirs("temp", exist_ok=True)
                with open("temp/input.audio", "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                extract_audio("temp/input.audio", "temp/audio.wav")
                text = transcribe("temp/audio.wav")
                summary, conclusion, sents = clean_and_summarize(text)
                
                st.success("Done!")
                st.write("### Summary")
                st.write(summary)
                shutil.rmtree("temp", ignore_errors=True)
