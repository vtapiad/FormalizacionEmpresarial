import os

# Silenciar warnings de LangChain (no siempre elimina el de Chroma, pero lo dejamos por consistencia)
os.environ["LANGCHAIN_SILENCE_WARNINGS"] = "true"
# Desactivar telemetría de Chroma
os.environ["ANONYMIZED_TELEMETRY"] = "false"

from dotenv import load_dotenv
from pathlib import Path

from langchain_community.vectorstores import Chroma

from src.helper import (
    load_documents,
    filter_to_minimal_docs,
    download_hugging_face_embeddings,
)

# ----------------------------
# Cargar variables de entorno
# ----------------------------
load_dotenv()

# Configuración (desde .env o defaults)
DOCUMENTS_PATH = os.getenv("DOCUMENTS_PATH", "./data")
CHROMA_DIR = os.getenv("CHROMA_DIR", "./chroma_db")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "tuempresa_docs")


def _get_indexed_sources(vectordb: Chroma) -> set[str]:
    """
    Devuelve el conjunto de 'source' ya indexados en la colección.
    Nota: Chroma.get() puede ser pesado si hay muchos chunks. Para tu escala actual está OK.
    """
    indexed_sources: set[str] = set()

    try:
        existing = vectordb.get(include=["metadatas"])
    except Exception:
        existing = None

    if existing and isinstance(existing, dict):
        metadatas = existing.get("metadatas") or []
        for m in metadatas:
            if isinstance(m, dict):
                src = m.get("source")
                if src:
                    indexed_sources.add(str(src))

    return indexed_sources


def main():
    data_dir = Path(DOCUMENTS_PATH)
    if not data_dir.exists():
        raise FileNotFoundError(f"No existe DOCUMENTS_PATH: {data_dir.resolve()}")

    # 1) Cargar documentos (PDF, PDF escaneado con OCR, DOCX)
    docs, stats = load_documents(data_dir=data_dir)
    print(
        f"Archivos detectados: {stats.files_total} | "
        f"cargados: {stats.files_loaded} | "
        f"omitidos: {stats.files_skipped} | "
        f"chunks totales: {len(docs)}"
    )

    if not docs:
        print("No hay documentos válidos para indexar.")
        return

    # Reducir metadata a lo mínimo necesario
    docs = filter_to_minimal_docs(docs)

    # 2) Embeddings (HuggingFace)
    embeddings = download_hugging_face_embeddings()

    # 3) Inicializar ChromaDB (persistente automático)
    vectordb = Chroma(
        collection_name=CHROMA_COLLECTION,
        embedding_function=embeddings,
        persist_directory=CHROMA_DIR,
    )

    # 4) Indexación incremental: solo agrega archivos (source) que no existan aún
    indexed_sources = _get_indexed_sources(vectordb)

    docs_to_add = [
        d for d in docs
        if d.metadata.get("source") and str(d.metadata.get("source")) not in indexed_sources
    ]

    if not docs_to_add:
        print("No hay documentos nuevos para indexar (todos los 'source' ya existen).")
        print(
            f"ChromaDB | colección: {CHROMA_COLLECTION} | directorio: {CHROMA_DIR}"
        )
        return

    # 5) Agregar solo los nuevos
    vectordb.add_documents(docs_to_add)

    # Reporte
    new_sources = {str(d.metadata.get("source")) for d in docs_to_add if d.metadata.get("source")}
    print(
        f"Indexación incremental completa | "
        f"archivos nuevos: {len(new_sources)} | "
        f"chunks agregados: {len(docs_to_add)}"
    )
    print(
        f"ChromaDB | colección: {CHROMA_COLLECTION} | "
        f"directorio: {CHROMA_DIR}"
    )


if __name__ == "__main__":
    main()
