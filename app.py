
"""
app.py — Streamlit UI for Multimodal PDF RAG Chat
Purple sidebar, white main area, green user bubbles, inline SVG bot icon
"""

import streamlit as st
import os
from dotenv import load_dotenv
from rag_core import process_pdf, answer_query
from svg_assets import WHITE_LOGO_SVG, BANNER_BOT_SVG, PURPLE_BOT_SVG

load_dotenv()

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="Multimodal PDF Chat",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────
# CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
* { font-family: 'Inter', sans-serif; box-sizing: border-box; }

/* Global */
html, body, [class*="css"], .stApp { background-color: #ffffff !important; color: #1a1a2e; }
.main .block-container { padding-top: 0 !important; max-width: 900px; background: #ffffff; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #5b21b6 0%, #4c1d95 100%) !important;
}
[data-testid="stSidebar"] * { color: #000000 !important; }
[data-testid="stSidebar"] .stMarkdown h2 {
    color: #e9d5ff !important; font-size: 0.75rem; font-weight: 700;
    letter-spacing: 0.12em; text-transform: uppercase; margin-bottom: 8px;
}
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15) !important; }
[data-testid="stSidebar"] [data-testid="stTextInput"] input {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    border-radius: 8px !important; color: #000000 !important; padding: 10px 14px !important;
}
[data-testid="stSidebar"] [data-testid="stTextInput"] input::placeholder { color: #000000 !important; }
[data-testid="stSidebar"] label { color: #e9d5ff !important; font-size: 0.82rem !important; font-weight: 500 !important; }
[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.08) !important;
    border: 2px dashed rgba(255,255,255,0.35) !important;
    border-radius: 10px !important; padding: 12px !important;
}
[data-testid="stSidebar"] [data-testid="stFileUploader"] * { color: #000000 !important; }
[data-testid="stSidebar"] .stButton button {
    background: rgba(255,255,255,0.12) !important;
    border: 1px solid rgba(255,255,255,0.3) !important;
    color: #ffffff !important; border-radius: 8px !important;
    font-size: 0.82rem !important; font-weight: 500 !important; transition: all 0.2s;
}
[data-testid="stSidebar"] .stButton button:hover { background: rgba(255,255,255,0.22) !important; }
[data-testid="stSidebar"] .stProgress > div > div { background-color: #00c48c !important; }

/* Top bar */
.app-topbar {
    background: linear-gradient(90deg, #7c3aed 0%, #5b21b6 100%);
    margin: 0 -1rem 1.5rem -1rem;
    padding: 16px 28px;
    border-radius: 0 0 16px 16px;
    display: flex; align-items: center; gap: 14px;
    box-shadow: 0 4px 20px rgba(124,58,237,0.25);
}
.app-topbar .bot-logo {
    width: 48px; height: 48px;
    background: rgba(255,255,255,0.18);
    border-radius: 12px; padding: 7px;
    display: flex; align-items: center; justify-content: center;
    flex-shrink: 0;
    animation: pulse-glow 2.5s ease-in-out infinite;
}
.app-topbar h1 { color: #ffffff; font-size: 1.4rem; font-weight: 700; margin: 0 0 2px; letter-spacing: -0.02em; }
.app-topbar .tagline { color: rgba(255,255,255,0.72); font-size: 0.8rem; margin: 0; }

/* Stats bar */
.stats-bar {
    background: #f5f3ff; border: 1.5px solid #ede9fe;
    border-radius: 12px; padding: 14px 20px;
    display: flex; gap: 28px; margin-bottom: 1.25rem; flex-wrap: wrap;
}
.stat-item { display: flex; flex-direction: column; gap: 2px; }
.stat-label { color: #7c3aed; font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; }
.stat-value { color: #1a1a2e; font-weight: 700; font-size: 1rem; }

/* Chat */
[data-testid="stChatMessage"] { background: transparent !important; border: none !important; padding: 4px 0 !important; }

/* Source badge */
.source-badge {
    display: inline-block; background: #f5f3ff; border: 1px solid #ddd6fe;
    border-radius: 6px; padding: 2px 10px; font-size: 0.73rem;
    color: #7c3aed; font-weight: 600; margin: 2px 3px;
}

/* Processing info */
.processing-info {
    background: #f5f3ff; border: 1px solid #ddd6fe;
    border-left: 3px solid #7c3aed; border-radius: 8px;
    padding: 12px 16px; font-size: 0.83rem; color: #4c1d95;
    margin-top: 10px; line-height: 1.7;
}

/* Welcome */
.welcome-wrapper { display: flex; flex-direction: column; align-items: center; padding: 20px 16px 8px; }

.upload-banner {
    background: linear-gradient(135deg, #7c3aed 0%, #5b21b6 100%);
    border-radius: 18px; padding: 32px 40px; text-align: center;
    color: white; margin-bottom: 28px;
    box-shadow: 0 6px 28px rgba(124,58,237,0.28);
    width: 100%; max-width: 560px;
}
.upload-banner .bot-hero { animation: float 3s ease-in-out infinite; display: block; margin: 0 auto 16px; }
.upload-banner h3 { font-size: 1.2rem; font-weight: 700; margin: 0 0 8px; }
.upload-banner p  { font-size: 0.85rem; opacity: 0.82; margin: 0; line-height: 1.5; }

/* Feature cards */
.feature-grid { display: flex; gap: 14px; justify-content: center; flex-wrap: wrap; width: 100%; max-width: 720px; margin-bottom: 20px; }
.feature-card {
    background: #ffffff; border: 1.5px solid #ede9fe; border-radius: 14px;
    padding: 20px 18px; width: 190px; text-align: left;
    box-shadow: 0 2px 10px rgba(124,58,237,0.06);
    transition: transform 0.2s, box-shadow 0.2s, border-color 0.2s;
}
.feature-card:hover { transform: translateY(-3px); box-shadow: 0 6px 20px rgba(124,58,237,0.13); border-color: #c4b5fd; }
.card-dot { width: 8px; height: 8px; background: #7c3aed; border-radius: 50%; margin-bottom: 10px; }
.card-title { color: #1a1a2e; font-size: 0.86rem; font-weight: 700; margin-bottom: 5px; }
.card-desc  { color: #6b7280; font-size: 0.76rem; line-height: 1.5; }

.powered-by { display: flex; align-items: center; gap: 8px; color: #9ca3af; font-size: 0.78rem; margin-top: 4px; }
.powered-by .dot { width: 7px; height: 7px; background: #00c48c; border-radius: 50%; animation: pulse-dot 1.8s ease-in-out infinite; }

/* Animations */
@keyframes float      { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-9px); } }
@keyframes pulse-dot  { 0%,100% { opacity:1; transform:scale(1); } 50% { opacity:0.5; transform:scale(0.8); } }
@keyframes pulse-glow { 0%,100% { box-shadow:0 0 0 0 rgba(255,255,255,0.1); } 50% { box-shadow:0 0 0 6px rgba(255,255,255,0.05); } }

/* Chat input */
[data-testid="stChatInput"] textarea {
    border: 2px solid #ede9fe !important; border-radius: 12px !important;
    background: #faf9ff !important; color: #1a1a2e !important; font-size: 0.9rem !important;
}
[data-testid="stChatInput"] textarea:focus { border-color: #7c3aed !important; box-shadow: 0 0 0 3px rgba(124,58,237,0.1) !important; }

/* Expander */
[data-testid="stExpander"] { border: 1px solid #ede9fe !important; border-radius: 10px !important; background: #faf9ff !important; }
[data-testid="stExpander"] summary { color: #7c3aed !important; font-size: 0.82rem !important; font-weight: 600 !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #f5f3ff; }
::-webkit-scrollbar-thumb { background: #c4b5fd; border-radius: 6px; }
::-webkit-scrollbar-thumb:hover { background: #7c3aed; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Session state
# ─────────────────────────────────────────
for key, val in [("messages", []), ("rag_state", None), ("file_id", None), ("pdf_stats", None)]:
    if key not in st.session_state:
        st.session_state[key] = val


# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
with st.sidebar:
    st.markdown("## Configuration")

    try:
        _default_key = st.secrets.get("GOOGLE_API_KEY", "")
    except Exception:
        _default_key = os.environ.get("GOOGLE_API_KEY", "")

    api_key = st.text_input(
        "Google API Key", type="password",
        placeholder="AIza...",
        help="Get your key from https://aistudio.google.com/",
        value=_default_key
    )

    st.markdown("---")
    st.markdown("## Document")

    uploaded_file = st.file_uploader(
        "Upload a PDF", type=["pdf"],
        help="Upload the PDF you want to chat with.",
        label_visibility="collapsed"
    )

    if uploaded_file:
        file_id = f"{uploaded_file.name}_{uploaded_file.size}"
        if st.session_state.file_id != file_id:
            if not api_key:
                st.warning("Enter your API key first.")
            else:
                st.markdown("""
                <div class="processing-info">
                <strong>Processing steps:</strong><br>
                1. Extract text &amp; images from PDF<br>
                2. Embed with CLIP (may take 30–90s)<br>
                3. Build FAISS vector index<br>
                4. Ready to chat!
                </div>""", unsafe_allow_html=True)

                progress_bar = st.progress(0, text="Starting...")

                def update_progress(current_page, total_pages):
                    pct = int((current_page / max(total_pages, 1)) * 90)
                    progress_bar.progress(pct, text=f"Processing page {current_page+1}/{total_pages}...")

                try:
                    state = process_pdf(uploaded_file.read(), progress_callback=update_progress)
                    progress_bar.progress(100, text="Done!")
                    st.session_state.rag_state   = state
                    st.session_state.file_id     = file_id
                    st.session_state.messages    = []
                    st.session_state.pdf_stats   = {
                        "name": uploaded_file.name,
                        "pages": state["page_count"],
                        "chunks": state["text_chunks"],
                        "images": state["image_count"],
                    }
                    st.success("PDF ready — start chatting!")
                except Exception as e:
                    st.error(f"Error processing PDF:\n{e}")

        elif st.session_state.pdf_stats:
            st.success(f"**{st.session_state.pdf_stats['name']}** loaded")

    st.markdown("---")
    st.markdown("## Session")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
    with col2:
        if st.button("New PDF", use_container_width=True):
            for k in ["rag_state", "file_id", "messages", "pdf_stats"]:
                st.session_state[k] = [] if k == "messages" else None
            st.rerun()

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.75rem;line-height:1.9;color:rgba(255,255,255,0.6);">
    <span style="color:rgba(255,255,255,0.9);font-weight:600;">Model</span> · Gemini 2.5 Flash<br>
    <span style="color:rgba(255,255,255,0.9);font-weight:600;">Embeddings</span> · CLIP ViT-B/32<br>
    <span style="color:rgba(255,255,255,0.9);font-weight:600;">Vector store</span> · FAISS (L2)<br>
    <span style="color:rgba(255,255,255,0.9);font-weight:600;">Retrieval k</span> · 5 docs
    </div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────
# Top header — inline SVG, NO f-string interpolation
# ─────────────────────────────────────────
topbar_html = (
    '<div class="app-topbar">'
    '<div class="bot-logo">' + WHITE_LOGO_SVG + '</div>'
    '<div>'
    '<h1>Multimodal PDF Chat</h1>'
    '<p class="tagline">Ask questions about your PDF — text and images, understood by Gemini 2.5 Flash</p>'
    '</div>'
    '</div>'
)
st.markdown(topbar_html, unsafe_allow_html=True)


# ─────────────────────────────────────────
# Stats bar
# ─────────────────────────────────────────
if st.session_state.pdf_stats:
    s = st.session_state.pdf_stats
    st.markdown(
        '<div class="stats-bar">'
        '<div class="stat-item"><span class="stat-label">Document</span>'
        f'<span class="stat-value" style="font-size:0.88rem;">{s["name"]}</span></div>'
        '<div class="stat-item"><span class="stat-label">Pages</span>'
        f'<span class="stat-value">{s["pages"]}</span></div>'
        '<div class="stat-item"><span class="stat-label">Text Chunks</span>'
        f'<span class="stat-value">{s["chunks"]}</span></div>'
        '<div class="stat-item"><span class="stat-label">Images Indexed</span>'
        f'<span class="stat-value">{s["images"]}</span></div>'
        '</div>',
        unsafe_allow_html=True
    )


# ─────────────────────────────────────────
# Welcome screen or Chat
# ─────────────────────────────────────────
if not st.session_state.rag_state:

    welcome_html = (
        '<div class="welcome-wrapper">'

        # Banner with floating bot SVG
        '<div class="upload-banner">'
        + BANNER_BOT_SVG +
        '<h3>Upload a PDF to get started</h3>'
        '<p>Use the sidebar to upload your document and enter your API key.<br>'
        'I can read both text and images inside your PDF.</p>'
        '</div>'

        # Section label
        '<div style="font-size:0.9rem;font-weight:700;color:#1a1a2e;margin-bottom:14px;align-self:flex-start;">'
        'What you can do'
        '</div>'

        # Feature cards
        '<div class="feature-grid">'
        '<div class="feature-card"><div class="card-dot"></div>'
        '<div class="card-title">Charts &amp; Graphs</div>'
        '<div class="card-desc">Ask about trends, values and insights hidden in visual charts</div></div>'

        '<div class="feature-card"><div class="card-dot"></div>'
        '<div class="card-title">Text &amp; Tables</div>'
        '<div class="card-desc">Extract facts, summarize sections and pull data from tables</div></div>'

        '<div class="feature-card"><div class="card-dot"></div>'
        '<div class="card-title">Diagrams</div>'
        '<div class="card-desc">Describe figures, flowcharts and technical diagrams in plain English</div></div>'

        '<div class="feature-card"><div class="card-dot"></div>'
        '<div class="card-title">Deep Search</div>'
        '<div class="card-desc">CLIP embeddings search text and images together in one index</div></div>'
        '</div>'

        # Powered by
        '<div class="powered-by"><div class="dot"></div>'
        'Powered by CLIP &nbsp;·&nbsp; FAISS &nbsp;·&nbsp; Gemini 2.5 Flash'
        '</div>'

        '</div>'
    )
    st.markdown(welcome_html, unsafe_allow_html=True)

else:
    # ── Chat history ──
    for msg in st.session_state.messages:
        avatar = PURPLE_BOT_SVG if msg["role"] == "assistant" else None
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("sources"):
                with st.expander("Retrieved sources", expanded=False):
                    for doc in msg["sources"]:
                        dtype = doc.metadata.get("type", "text")
                        page  = doc.metadata.get("page", "?")
                        if dtype == "text":
                            preview = doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
                            st.markdown(f'<span class="source-badge">p.{page} · text</span> {preview}', unsafe_allow_html=True)
                        else:
                            img_id  = doc.metadata.get("image_id", "")
                            img_b64 = st.session_state.rag_state["image_data_store"].get(img_id)
                            st.markdown(f'<span class="source-badge">p.{page} · image</span>', unsafe_allow_html=True)
                            if img_b64:
                                st.image(f"data:image/png;base64,{img_b64}", width=300, caption=f"Image from page {page}")

    # ── Chat input ──
    if prompt := st.chat_input("Ask a question about the document..."):
        if not api_key:
            st.error("Enter your Google API key in the sidebar.")
        else:
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            with st.chat_message("assistant", avatar=PURPLE_BOT_SVG):
                with st.spinner("Searching document and generating answer..."):
                    try:
                        answer, sources = answer_query(
                            query=prompt,
                            state=st.session_state.rag_state,
                            api_key=api_key
                        )
                        st.markdown(answer)

                        with st.expander("Retrieved sources", expanded=False):
                            for doc in sources:
                                dtype = doc.metadata.get("type", "text")
                                page  = doc.metadata.get("page", "?")
                                if dtype == "text":
                                    preview = doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
                                    st.markdown(f'<span class="source-badge">p.{page} · text</span> {preview}', unsafe_allow_html=True)
                                else:
                                    img_id  = doc.metadata.get("image_id", "")
                                    img_b64 = st.session_state.rag_state["image_data_store"].get(img_id)
                                    st.markdown(f'<span class="source-badge">p.{page} · image</span>', unsafe_allow_html=True)
                                    if img_b64:
                                        st.image(f"data:image/png;base64,{img_b64}", width=300, caption=f"Image from page {page}")

                        st.session_state.messages.append({
                            "role": "assistant", "content": answer, "sources": sources
                        })
                    except Exception as e:
                        err_msg = f"Error: {e}"
                        st.error(err_msg)
                        st.session_state.messages.append({
                            "role": "assistant", "content": err_msg, "sources": []
                        })

