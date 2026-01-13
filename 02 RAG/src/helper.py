# src/helper.py
"""
src/helper.py

- Lee parámetros RAG CENTRALIZADOS desde utils.py (get_rag_params)
- Logging explícito de archivos OMITIDOS con razón (texto vacío / error)
- Document import desde langchain_core
- Normalización defensiva de texto (Unicode) para reducir mojibake/bytes raros
- OCR fallback con lang="spa"
- Umbral OCR más alto para PDFs donde extract_text() devuelve solo headers
- FILTRO de chunks cortos para evitar indexar encabezados
"""

from __future__ import annotations

import asyncio
import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

load_dotenv()

try:
    from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore
except Exception:
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore

from .utils import extract_text_from_file, get_rag_params

SUPPORTED_EXTS = {".pdf", ".txt", ".docx", ".jsonl"}

RAG = get_rag_params()
CHUNK_SIZE = int(RAG["CHUNK_SIZE"])
CHUNK_OVERLAP = int(RAG["CHUNK_OVERLAP"])

_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    separators=["\n\n", "\n", ".", "!", "?", ",", ";", ":", " "],
)


@dataclass
class LoadStats:
    files_total: int
    files_loaded: int
    files_skipped: int


def _run_async(coro):
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop and loop.is_running():
        return asyncio.run_coroutine_threadsafe(coro, loop).result()
    return asyncio.run(coro)


def _normalize_text(s: str) -> str:
    if not isinstance(s, str):
        return s

    s = s.replace("\x00", " ")
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = unicodedata.normalize("NFKC", s)

    s = "".join(ch if (ch == "\n" or ch == "\t" or ord(ch) >= 32) else " " for ch in s)
    return s


def _split_paragraphs(text: str) -> List[str]:
    norm = _normalize_text(text)
    paras = [p.strip() for p in re.split(r"\n\s*\n+", norm) if p.strip()]

    if len(paras) == 1 and "\n" in paras[0]:
        lines = [ln.strip() for ln in paras[0].split("\n") if ln.strip()]
        if len(lines) > 1:
            return lines

    return paras


def _looks_like_header_only(text: str) -> bool:
    """
    Heurística simple: detecta cuando el texto parece solo portada/encabezados.
    No es perfecta, pero reduce indexación de basura.
    """
    t = _normalize_text(text or "").strip()
    if not t:
        return True

    # Si casi no hay signos de puntuación típicos de contenido (.,;:)
    punct = sum(t.count(ch) for ch in [".", ";", ":", "¿", "?", "¡", "!"])
    if punct == 0 and len(t) < 1200:
        return True

    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    if len(lines) <= 5 and len(t) < 800:
        return True

    # Muy pocas palabras "largas" suele ser señal de encabezados/razón social
    words = re.findall(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{4,}", t)
    if len(words) < 25 and len(t) < 1200:
        return True

    return False


def _documents_from_text(text: str, source: str) -> List[Document]:
    docs: List[Document] = []
    text = _normalize_text(text)
    paragraphs = _split_paragraphs(text)

    for p_i, para in enumerate(paragraphs):
        chunks = _SPLITTER.split_text(para) if para else []
        for c_i, chunk in enumerate(chunks):
            chunk = _normalize_text((chunk or "").strip())

            # FILTRO CLAVE: evita indexar encabezados/títulos sueltos
            if not chunk or len(chunk) < 80:
                continue

            docs.append(
                Document(
                    page_content=chunk,
                    metadata={"source": source, "paragraph": p_i, "chunk": c_i},
                )
            )
    return docs


def _try_ocr_pdf(file_bytes: bytes) -> str:
    try:
        from .utils import extract_text_from_pdf_ocr

        res = extract_text_from_pdf_ocr(file_bytes)
        if asyncio.iscoroutine(res):
            res = _run_async(res)
        return _normalize_text(res or "")
    except Exception:
        pass

    try:
        from pdf2image import convert_from_bytes  # type: ignore
        import pytesseract  # type: ignore

        images = convert_from_bytes(file_bytes)
        texts = []
        for img in images:
            texts.append(pytesseract.image_to_string(img, lang="spa"))
        return _normalize_text("\n\n".join(t for t in texts if t and t.strip()))
    except Exception:
        return ""


def _extract_text_for_file(path: Path) -> Tuple[str, str]:
    ext = path.suffix.lower().lstrip(".")
    file_bytes = path.read_bytes()

    if ext == "jsonl":
        return "", "native"

    text = _run_async(extract_text_from_file(file_bytes, ext))
    text = _normalize_text(text or "")

    if ext == "pdf":
        # Si es corto o parece portada/headers, intenta OCR
        if (not text.strip()) or len(text.strip()) < 800 or _looks_like_header_only(text):
            ocr_text = _try_ocr_pdf(file_bytes)
            if ocr_text and ocr_text.strip():
                return ocr_text, "ocr"

    return text, "native"


def load_documents(data_dir: str | Path | None = None) -> Tuple[List[Document], LoadStats]:
    if data_dir is None:
        data_dir = os.getenv("DOCUMENTS_PATH", "./data")

    data_path = Path(data_dir)
    if not data_path.exists() or not data_path.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de documentos: {data_path}")

    files = [p for p in data_path.rglob("*") if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS]

    docs: List[Document] = []
    loaded = 0
    skipped = 0

    for f in files:
        source = str(f)
        ext = f.suffix.lower()

        try:
            if ext == ".jsonl":
                with f.open("r", encoding="utf-8", errors="replace") as fh:
                    for line_no, line in enumerate(fh, start=1):
                        line = _normalize_text(line.strip())
                        if not line:
                            continue
                        if len(line) < 80:
                            continue
                        docs.append(Document(page_content=line, metadata={"source": source, "line": line_no}))
                loaded += 1
                continue

            text, mode = _extract_text_for_file(f)
            if not text.strip():
                skipped += 1
                print(f"[OMITIDO] {source} | razón: texto vacío | modo: {mode}")
                continue

            file_docs = _documents_from_text(text, source=source)
            if not file_docs:
                skipped += 1
                print(f"[OMITIDO] {source} | razón: sin chunks útiles | modo: {mode}")
                continue

            for d in file_docs:
                d.metadata["mode"] = mode
            docs.extend(file_docs)
            loaded += 1

        except Exception as e:
            skipped += 1
            print(f"[OMITIDO] {source} | error: {type(e).__name__}: {e}")

    stats = LoadStats(files_total=len(files), files_loaded=loaded, files_skipped=skipped)
    return docs, stats


def filter_to_minimal_docs(docs: List[Document]) -> List[Document]:
    minimal_docs: List[Document] = []
    for doc in docs:
        src = doc.metadata.get("source")
        keep = {k: v for k, v in doc.metadata.items() if k in {"source", "mode", "paragraph", "chunk", "line"}}
        keep["source"] = src
        minimal_docs.append(Document(page_content=doc.page_content, metadata=keep))
    return minimal_docs


def download_hugging_face_embeddings(model_name: str | None = None):
    if model_name is None:
        model_name = "sentence-transformers/all-MiniLM-L6-v2"
    return HuggingFaceEmbeddings(model_name=model_name)
