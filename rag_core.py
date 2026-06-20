"""
rag_core.py — Multimodal PDF RAG pipeline
Handles: PDF parsing, CLIP embedding, FAISS indexing, Gemini retrieval
"""

import os
import fitz  # PyMuPDF
import faiss
import torch
import base64
import io
import numpy as np
from PIL import Image
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.messages import HumanMessage
from transformers import CLIPProcessor, CLIPModel


# ─────────────────────────────────────────
# CLIP model — loaded once, cached globally
# ─────────────────────────────────────────

_clip_model = None
_clip_processor = None


def load_clip():
    """Load CLIP model and processor (singleton)."""
    global _clip_model, _clip_processor
    if _clip_model is None:
        _clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        _clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
        _clip_model.eval()
    return _clip_model, _clip_processor


# ─────────────────────────────────────────
# Embedding helpers
# ─────────────────────────────────────────

def embed_text(text: str) -> np.ndarray:
    """Embed a text string using CLIP text encoder → (512,) float32 array."""
    model, processor = load_clip()
    inputs = processor(
        text=[text],
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    with torch.no_grad():
        outputs = model.text_model(**inputs)
        features = outputs.pooler_output
        features = features / torch.norm(features, p=2, dim=-1, keepdim=True)
    return features.squeeze().cpu().numpy()


def embed_image(pil_image: Image.Image) -> np.ndarray:
    """Embed a PIL image using CLIP vision encoder → (512,) float32 array."""
    model, processor = load_clip()
    inputs = processor(images=pil_image, return_tensors="pt")
    with torch.no_grad():
        vision_outputs = model.vision_model(pixel_values=inputs["pixel_values"])
        pooled = vision_outputs.pooler_output
        features = model.visual_projection(pooled)
        features = features / torch.norm(features, p=2, dim=-1, keepdim=True)
    return features.squeeze().cpu().numpy()


# ─────────────────────────────────────────
# PDF processing
# ─────────────────────────────────────────

def process_pdf(pdf_bytes: bytes, progress_callback=None) -> dict:
    """
    Parse a PDF from raw bytes.
    Returns a dict with:
      - vector_store: FAISS store (precomputed embeddings)
      - image_data_store: {image_id: base64_string}
      - all_docs: list of LangChain Documents
      - page_count: int
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    all_docs = []
    all_embeddings = []
    image_data_store = {}

    total_pages = len(doc)

    for i, page in enumerate(doc):

        if progress_callback:
            progress_callback(i, total_pages)

        # ── Text ──────────────────────────────────────
        text = page.get_text()
        if text.strip():
            temp_doc = Document(
                page_content=text,
                metadata={"page": i + 1, "type": "text"}
            )
            text_chunks = splitter.split_documents([temp_doc])
            for chunk in text_chunks:
                try:
                    emb = embed_text(chunk.page_content)
                    if emb.shape == (512,):
                        all_embeddings.append(emb)
                        all_docs.append(chunk)
                except Exception as e:
                    print(f"[WARN] Text embed error page {i+1}: {e}")

        # ── Images ────────────────────────────────────
        for img_index, img in enumerate(page.get_images(full=True)):
            try:
                xref = img[0]
                base_image = doc.extract_image(xref)
                if "image" not in base_image:
                    continue

                pil_image = Image.open(io.BytesIO(base_image["image"])).convert("RGB")
                image_id = f"page_{i+1}_img_{img_index}"

                # Store as base64
                buf = io.BytesIO()
                pil_image.save(buf, format="PNG")
                image_data_store[image_id] = base64.b64encode(buf.getvalue()).decode()

                emb = embed_image(pil_image)
                if emb.shape != (512,):
                    continue

                all_embeddings.append(emb)
                all_docs.append(Document(
                    page_content=f"[Image: {image_id}]",
                    metadata={"page": i + 1, "type": "image", "image_id": image_id}
                ))

            except Exception as e:
                print(f"[WARN] Image embed error page {i+1}: {e}")

    doc.close()

    if not all_embeddings:
        raise ValueError("No content could be extracted from this PDF.")

    # Build FAISS vector store with precomputed embeddings
    embeddings_array = np.vstack(all_embeddings).astype("float32")
    vector_store = FAISS.from_embeddings(
        text_embeddings=[(d.page_content, e) for d, e in zip(all_docs, embeddings_array)],
        embedding=None,
        metadatas=[d.metadata for d in all_docs]
    )

    return {
        "vector_store": vector_store,
        "image_data_store": image_data_store,
        "all_docs": all_docs,
        "page_count": total_pages,
        "text_chunks": sum(1 for d in all_docs if d.metadata["type"] == "text"),
        "image_count": len(image_data_store),
    }


# ─────────────────────────────────────────
# Retrieval + Answer
# ─────────────────────────────────────────

def retrieve_multimodal(query: str, state: dict, k: int = 5) -> list:
    """Retrieve top-k docs using CLIP query embedding."""
    query_emb = embed_text(query)
    return state["vector_store"].similarity_search_by_vector(
        embedding=query_emb, k=k
    )


def build_multimodal_message(query: str, retrieved_docs: list, image_data_store: dict) -> HumanMessage:
    """Pack retrieved text + images into a single HumanMessage for Gemini."""
    content = []

    content.append({"type": "text", "text": f"Question: {query}\n\nContext:\n"})

    text_docs = [d for d in retrieved_docs if d.metadata.get("type") == "text"]
    image_docs = [d for d in retrieved_docs if d.metadata.get("type") == "image"]

    if text_docs:
        text_context = "\n\n".join(
            f"[Page {d.metadata['page']}]: {d.page_content}"
            for d in text_docs
        )
        content.append({"type": "text", "text": f"Text excerpts:\n{text_context}\n"})

    for doc in image_docs:
        image_id = doc.metadata.get("image_id")
        if image_id and image_id in image_data_store:
            content.append({"type": "text", "text": f"\n[Image from page {doc.metadata['page']}]:\n"})
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image_data_store[image_id]}"}
            })

    content.append({
        "type": "text",
        "text": "\n\nPlease answer the question based on the provided text and images. Be concise and specific."
    })

    return HumanMessage(content=content)


def answer_query(query: str, state: dict, api_key: str) -> tuple[str, list]:
    """
    Run the full RAG pipeline for a user query.
    Returns (answer_string, retrieved_docs_list)
    """
    resolved_key = api_key or os.environ.get("GOOGLE_API_KEY", "")
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=resolved_key
    )

    retrieved_docs = retrieve_multimodal(query, state, k=5)
    message = build_multimodal_message(query, retrieved_docs, state["image_data_store"])
    response = llm.invoke([message])

    return response.content, retrieved_docs