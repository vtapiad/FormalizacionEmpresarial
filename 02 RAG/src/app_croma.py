import os
from pathlib import Path
from flask import Flask, render_template, request
from dotenv import load_dotenv

from src.helper import download_hugging_face_embeddings
from src.prompt import system_prompt
from src.utils import get_rag_params

from langchain_chroma import Chroma
from chromadb.config import Settings

from langchain_openai import ChatOpenAI
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader


# ----------------------------
# Cargar variables de entorno
# ----------------------------
load_dotenv()

# OpenRouter / OpenAI compatible
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")

LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.3))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", 1024))

HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", 8008))

OPENROUTER_HTTP_REFERER = os.getenv("OPENROUTER_HTTP_REFERER", "http://localhost:8080")
OPENROUTER_APP_TITLE = os.getenv("OPENROUTER_APP_TITLE", "TuEmpresa-ChatBot")

# Chroma
CHROMA_PERSIST_DIRECTORY = os.getenv("CHROMA_PERSIST_DIRECTORY", "./chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "tuempresa-chatbot")

# Data local (en tu proyecto actual: ./data)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))


def _require_env(name: str, value: str | None):
    if not value:
        raise ValueError(f"Falta {name} en tu archivo .env")


_require_env("OPENROUTER_API_KEY", OPENROUTER_API_KEY)


# ----------------------------
# Normalización de salida (estricta)
# ----------------------------
def _normalize_whitespace(text: str) -> str:
    """
    Elimina TODAS las líneas vacías y vuelve a insertar separadores
    solo antes de:
    - Para más información...
    - Fuente:
    """
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n")

    raw_lines = [ln.strip() for ln in text.split("\n")]
    # Quitar líneas vacías completamente
    lines = [ln for ln in raw_lines if ln]

    out = []
    for ln in lines:
        low = ln.lower()

        is_whatsapp = low.startswith("para más información contacta por whatsapp con un asesor")
        is_fuente = low.startswith("fuente:")

        # Insertar separador de sección (una sola línea en blanco) antes de WhatsApp/Fuente
        if (is_whatsapp or is_fuente) and out:
            if out[-1] != "":
                out.append("")

        out.append(ln)

    return "\n".join(out).strip()


def _extract_sources(ctx_docs) -> list[str]:
    seen = set()
    sources = []
    for d in ctx_docs or []:
        src = None
        try:
            src = d.metadata.get("source")
        except Exception:
            src = None

        if not src:
            continue

        name = os.path.basename(str(src))
        if name and name not in seen:
            seen.add(name)
            sources.append(name)
    return sources


def _remove_existing_source_block(text: str) -> str:
    if not text:
        return ""
    idx = text.lower().find("fuente:")
    if idx == -1:
        return text.strip()
    return text[:idx].rstrip()


def _append_sources(text: str, sources: list[str]) -> str:
    out = (text or "").strip()

    out += "\n\nFuente:"
    if sources:
        for s in sources:
            out += f"\n- {s}"
    else:
        out += "\n- No disponible"

    return out


# ----------------------------
# Ingesta local hacia Chroma (desde ./data)
# ----------------------------
def _list_data_files(base_dir: Path) -> list[Path]:
    if not base_dir.exists():
        return []
    out = []
    for ext in ("*.pdf", "*.docx", "*.txt"):
        out.extend(base_dir.rglob(ext))
    return sorted(out, key=lambda p: str(p).lower())


def _load_file_as_documents(fp: Path) -> list[Document]:
    suf = fp.suffix.lower()
    if suf == ".pdf":
        return PyPDFLoader(str(fp)).load()
    if suf == ".docx":
        return Docx2txtLoader(str(fp)).load()
    if suf == ".txt":
        return TextLoader(str(fp), encoding="utf-8").load()
    return []


def _chroma_has_source(vs: Chroma, source_name: str) -> bool:
    """
    Evita reinsertar documentos ya indexados.
    Usa filtro por metadata 'source'.
    """
    try:
        res = vs._collection.get(where={"source": source_name}, include=["ids"])
        ids = res.get("ids") or []
        return len(ids) > 0
    except Exception:
        return False


def ingest_local_data(vs: Chroma, base_dir: Path, splitter: RecursiveCharacterTextSplitter) -> dict:
    files = _list_data_files(base_dir)
    if not files:
        return {"indexed": 0, "skipped": 0, "files": 0}

    indexed = 0
    skipped = 0

    for fp in files:
        source_name = fp.name

        if _chroma_has_source(vs, source_name):
            skipped += 1
            continue

        docs = _load_file_as_documents(fp)
        if not docs:
            skipped += 1
            continue

        # Normalizar metadata: guardar solo nombre del archivo como source
        for d in docs:
            d.metadata = d.metadata or {}
            d.metadata["source"] = source_name

        chunks = splitter.split_documents(docs)
        if not chunks:
            skipped += 1
            continue

        vs.add_documents(chunks)
        indexed += 1

    try:
        vs.persist()
    except Exception:
        pass

    return {"indexed": indexed, "skipped": skipped, "files": len(files)}


# ----------------------------
# App + RAG
# ----------------------------
app = Flask(__name__)

RAG = get_rag_params()
TOP_K_RESULTS = int(RAG["TOP_K_RESULTS"])
CHUNK_SIZE = int(RAG["CHUNK_SIZE"])
CHUNK_OVERLAP = int(RAG["CHUNK_OVERLAP"])

embeddings = download_hugging_face_embeddings()

docsearch = Chroma(
    collection_name=CHROMA_COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_PERSIST_DIRECTORY,
    client_settings=Settings(anonymized_telemetry=False),
)

retriever = docsearch.as_retriever(
    search_type="similarity",
    search_kwargs={"k": TOP_K_RESULTS}
)

ChatModel = ChatOpenAI(
    model=LLM_MODEL,
    temperature=LLM_TEMPERATURE,
    max_tokens=LLM_MAX_TOKENS,
    api_key=OPENROUTER_API_KEY,
    base_url=OPENROUTER_BASE_URL,
    default_headers={
        "HTTP-Referer": OPENROUTER_HTTP_REFERER,
        "X-Title": OPENROUTER_APP_TITLE,
    },
)

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{input}"),
    ]
)

question_answer_chain = create_stuff_documents_chain(ChatModel, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Ingesta al iniciar: ./data -> Chroma
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", ".", "!", "?", ";", ":", ",", " "],
)

_ingest_stats = ingest_local_data(docsearch, DATA_DIR, text_splitter)
print(
    f"[CHROMA] data_dir={DATA_DIR.resolve()} "
    f"persist={Path(CHROMA_PERSIST_DIRECTORY).resolve()} "
    f"files={_ingest_stats['files']} indexed={_ingest_stats['indexed']} skipped={_ingest_stats['skipped']}"
)


@app.route("/")
def index():
    return render_template("chat.html")


@app.route("/get", methods=["GET", "POST"])
def chat():
    msg = request.form.get("msg", "").strip()
    if not msg:
        return "Por favor, ingresa una consulta."

    response = rag_chain.invoke({"input": msg})

    answer = str(response.get("answer", "") or "").strip()
    ctx_docs = response.get("context", [])

    # 1) Evitar duplicado: eliminar cualquier 'Fuente:' generado por el modelo
    answer = _remove_existing_source_block(answer)

    # 2) Extraer fuentes del contexto del RAG (metadata)
    sources = _extract_sources(ctx_docs)

    # 3) Agregar Fuente UNA sola vez (backend)
    answer = _append_sources(answer, sources)

    # 4) Normalizar para que NO haya líneas vacías
    answer = _normalize_whitespace(answer)

    return answer


@app.route("/ingest", methods=["POST"])
def ingest_endpoint():
    """
    Reindexa solo archivos nuevos en ./data (no duplica por 'source').
    """
    stats = ingest_local_data(docsearch, DATA_DIR, text_splitter)
    return {
        "status": "ok",
        "data_dir": str(DATA_DIR),
        "persist_directory": CHROMA_PERSIST_DIRECTORY,
        "collection": CHROMA_COLLECTION_NAME,
        "stats": stats,
    }


if __name__ == "__main__":
    app.run(host=HOST, port=PORT, debug=True)
