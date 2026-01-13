# src/utils.py
# Utilidades de extracción de texto y configuración RAG CENTRALIZADA

from __future__ import annotations

import asyncio
import io
import json
import os
from typing import List, Dict

from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document as DocxDocument

# -------------------------------------------------
# Cargar variables de entorno UNA SOLA VEZ
# -------------------------------------------------
load_dotenv()

# -------------------------------------------------
# Parámetros RAG CENTRALIZADOS
# -------------------------------------------------
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 1000))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 200))
TOP_K_RESULTS = int(os.getenv("TOP_K_RESULTS", 4))


def get_rag_params() -> Dict[str, int]:
    """
    Devuelve todos los parámetros RAG centralizados.
    Usado por helper.py y app.py.
    """
    return {
        "CHUNK_SIZE": CHUNK_SIZE,
        "CHUNK_OVERLAP": CHUNK_OVERLAP,
        "TOP_K_RESULTS": TOP_K_RESULTS,
    }


# -------------------------------------------------
# DOCX
# -------------------------------------------------
async def extract_text_from_docx(file_content: bytes) -> str:
    return await asyncio.to_thread(_extract_text_from_docx_sync, file_content)


def _extract_text_from_docx_sync(file_content: bytes) -> str:
    doc = DocxDocument(io.BytesIO(file_content))
    parts: List[str] = []
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        if text:
            parts.append(text)
    return "\n".join(parts)


# -------------------------------------------------
# TXT
# -------------------------------------------------
async def extract_text_from_txt(file_content: bytes) -> str:
    return await asyncio.to_thread(_extract_text_from_txt_sync, file_content)


def _extract_text_from_txt_sync(file_content: bytes) -> str:
    try:
        return file_content.decode("utf-8")
    except UnicodeDecodeError:
        return file_content.decode("latin-1", errors="ignore")


# -------------------------------------------------
# PDF (pypdf, NO PyPDF2)
# -------------------------------------------------
async def extract_text_from_pdf(file_content: bytes) -> str:
    return await asyncio.to_thread(_extract_text_from_pdf_sync, file_content)


def _extract_text_from_pdf_sync(file_content: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_content))
    parts: List[str] = []

    for page in reader.pages:
        try:
            text = page.extract_text()
        except Exception:
            text = None

        if text and text.strip():
            parts.append(text.strip())

    return "\n\n".join(parts)

# -------------------------------------------------
# PDF escaneados NO soportados
# -------------------------------------------------
# --- OCR para PDF escaneado (opcional) ---
async def extract_text_from_pdf_ocr(file_content: bytes) -> str:
    return await asyncio.to_thread(_extract_text_from_pdf_ocr_sync, file_content)


def _extract_text_from_pdf_ocr_sync(file_content: bytes) -> str:
    """
    Convierte cada página del PDF a imagen y aplica OCR.
    Requiere dependencias:
      - pdf2image
      - pytesseract
    Y en el SO:
      - poppler (para pdf2image)
      - tesseract-ocr (+ idioma spa si aplica)
    """
    try:
        from pdf2image import convert_from_bytes  # type: ignore
        import pytesseract  # type: ignore
    except Exception:
        return ""

    try:
        images = convert_from_bytes(file_content)
    except Exception:
        return ""

    texts = []
    for img in images:
        try:
            txt = pytesseract.image_to_string(img, lang="spa")  # cambia lang si necesitas
        except Exception:
            txt = ""
        if txt and txt.strip():
            texts.append(txt)

    return "\n\n".join(texts)

# -------------------------------------------------
# JSONL
# -------------------------------------------------
def extract_text_from_jsonl(file_content: bytes) -> str:
    try:
        raw = file_content.decode("utf-8")
    except UnicodeDecodeError:
        raw = file_content.decode("latin-1", errors="ignore")

    blocks: List[str] = []

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue

        try:
            obj = json.loads(line)
        except Exception:
            blocks.append(line)
            continue

        # Formato ShareGPT
        if isinstance(obj, dict) and "messages" in obj:
            user_msgs = []
            assistant_msgs = []

            for m in obj.get("messages", []):
                if not isinstance(m, dict):
                    continue
                if m.get("role") == "user":
                    user_msgs.append(str(m.get("content", "")))
                elif m.get("role") == "assistant":
                    assistant_msgs.append(str(m.get("content", "")))

            if user_msgs:
                blocks.append("Pregunta: " + " ".join(user_msgs))
            if assistant_msgs:
                blocks.append("Respuesta: " + " ".join(assistant_msgs))
        else:
            blocks.append(json.dumps(obj, ensure_ascii=False))

    return "\n\n".join(b for b in blocks if b.strip())


# -------------------------------------------------
# DISPATCHER PRINCIPAL
# -------------------------------------------------
async def extract_text_from_file(file_content: bytes, file_type: str) -> str:
    """
    Extrae texto según tipo de archivo.
    file_type: txt | pdf | docx | jsonl
    """
    file_type = (file_type or "").lower().strip()

    if file_type == "txt":
        return await extract_text_from_txt(file_content)
    if file_type == "pdf":
        return await extract_text_from_pdf(file_content)
    if file_type == "docx":
        return await extract_text_from_docx(file_content)
    if file_type == "jsonl":
        return extract_text_from_jsonl(file_content)

    raise ValueError(f"Tipo de archivo no soportado: {file_type}")
