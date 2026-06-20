# 📄 Multimodal PDF Chat

An AI-powered Streamlit app that lets you **upload any PDF and chat with it** — understanding both text and images using CLIP embeddings and Gemini 2.5 Flash.

![Python](https://img.shields.io/badge/Python-3.11+-blue?style=flat-square&logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red?style=flat-square&logo=streamlit)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-green?style=flat-square)
![Gemini](https://img.shields.io/badge/Gemini-2.5%20Flash-purple?style=flat-square&logo=google)

---

## ✨ Features

- 📤 **Upload any PDF** — drag and drop in the sidebar
- 🖼️ **Understands images too** — charts, diagrams, figures are all indexed
- 🔍 **CLIP embeddings** — text and images searched in the same vector space
- ⚡ **FAISS vector store** — fast similarity search over all PDF content
- 💬 **Chat interface** — ask questions, get answers with source references
- 🎨 **Clean UI** — purple sidebar, white main area, custom bot SVG icon

---

## 🛠️ Tech Stack

| Component | Technology |
|---|---|
| UI | Streamlit |
| LLM | Gemini 2.5 Flash (via LangChain) |
| Embeddings | CLIP ViT-B/32 (text + image) |
| Vector Store | FAISS |
| PDF Parsing | PyMuPDF (fitz) |
| Framework | LangChain, LangGraph |

---

## 📁 Project Structure

```
multimodal-pdf-chat/
├── app.py              # Streamlit UI
├── rag_core.py         # PDF processing + RAG pipeline
├── svg_assets.py       # Inline SVG bot icon (auto-generated)
├── requirements.txt    # Python dependencies
├── .env                # Your API key (never commit this)
└── .gitignore
```

---

## 🚀 How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/your-username/multimodal-pdf-chat.git
cd multimodal-pdf-chat
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> ⏱️ First install takes 5–10 minutes (PyTorch + Transformers are large packages)

### 4. Add your Google API key

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your-google-api-key-here
```

Get a free API key at: [https://aistudio.google.com/](https://aistudio.google.com/)

### 5. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## 💡 How It Works

```
PDF Upload
    │
    ▼
PyMuPDF extracts text chunks + embedded images
    │
    ▼
CLIP ViT-B/32 embeds everything into 512-dim vectors
(text and images share the same vector space)
    │
    ▼
FAISS indexes all embeddings
    │
    ▼
User asks a question
    │
    ▼
CLIP embeds the query → FAISS retrieves top-5 chunks
    │
    ▼
Gemini 2.5 Flash receives text + images → generates answer
```

---

## ⚠️ Notes

- **First PDF processing takes some time** — CLIP runs on CPU by default
- The CLIP model (~600MB) is downloaded automatically on first run
- Large PDFs (50+ pages with many images) may use significant RAM
- Your `.env` file is in `.gitignore` — never commit your API key

---

## 📄 License

MIT License — feel free to use and modify.
