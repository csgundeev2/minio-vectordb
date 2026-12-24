"""Upload PDFs to AIStor, index them in Chroma, and ask questions via Ollama."""
import logging
import os
import tempfile
import threading
import uuid
from pathlib import Path

import chromadb
import pymupdf
import requests
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from minio import Minio
from minio.error import S3Error
from pydantic import BaseModel, Field

from rag_utils import build_prompt, chunk_id, safe_filename, split_text

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("minio-vectordb")
ROOT = Path(__file__).resolve().parent
MINIO_ENDPOINT = os.getenv("MINIO_ENDPOINT", "aistor-server.aistor-server.svc.cluster.local:443")
MINIO_SECURE = os.getenv("MINIO_SECURE", "true").lower() == "true"
MINIO_CERT_CHECK = os.getenv("MINIO_CERT_CHECK", "false").lower() == "true"
if MINIO_SECURE and not MINIO_CERT_CHECK:
    log.warning("AIStor HTTPS certificate verification is disabled (local lab only).")
BUCKET = os.getenv("MINIO_BUCKET", "documents")
PREFIX = "pdf-rag/"
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://host.docker.internal:11434").rstrip("/")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
# LLM_MODEL = os.getenv("LLM_MODEL", "gemma3:12b")
LLM_MODEL = os.getenv("LLM_MODEL", "gemma4:26b")
CHROMA_HOST = os.getenv("CHROMA_HOST", "chromadb")
CHROMA_PORT = int(os.getenv("CHROMA_PORT", "8000"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "documents")
TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "300"))
MAX_BYTES = int(os.getenv("MAX_PDF_MB", "25")) * 1024 * 1024
MAX_CHUNKS = 2000
INDEX_LOCK = threading.Lock()

app = FastAPI(title="MinIO VectorDB")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


def storage():
    return Minio(
        MINIO_ENDPOINT,
        access_key=os.environ["MINIO_ACCESS_KEY"],
        secret_key=os.environ["MINIO_SECRET_KEY"],
        secure=MINIO_SECURE,
        cert_check=MINIO_CERT_CHECK,
    )


def ensure_bucket(client):
    if not client.bucket_exists(BUCKET):
        try:
            client.make_bucket(BUCKET)
        except S3Error as exc:
            if exc.code != "BucketAlreadyOwnedByYou":
                raise


def vector_collection():
    client = chromadb.HttpClient(host=CHROMA_HOST, port=CHROMA_PORT)
    return client.get_or_create_collection(
        name=COLLECTION, embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embedding_model": EMBEDDING_MODEL},
    )


def checked_collection():
    c = vector_collection()
    if (c.metadata or {}).get("embedding_model") != EMBEDDING_MODEL:
        raise RuntimeError("Embedding model changed. Use a new collection or rebuild the index.")
    return c


def ollama_post(path, payload):
    response = requests.post(OLLAMA_URL + path, json=payload, timeout=(10, TIMEOUT))
    if not response.ok:
        raise RuntimeError(f"Ollama {path}: HTTP {response.status_code}: {response.text[:400]}")
    return response.json()


def create_embeddings(texts):
    result = ollama_post("/api/embed", {"model": EMBEDDING_MODEL, "input": texts})
    vectors = result["embeddings"]
    if len(vectors) != len(texts):
        raise RuntimeError("Unexpected embedding count from Ollama.")
    return vectors


def parse_pdf(path):
    chunks = []
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDFs are not supported.")
        for page_no, page in enumerate(doc, 1):
            for index, text in enumerate(split_text(page.get_text(sort=True))):
                chunks.append((page_no, index, text))
                if len(chunks) > MAX_CHUNKS:
                    raise ValueError("PDF exceeds the 2,000-chunk limit.")
    if not chunks:
        raise ValueError("No extractable text found. Scanned PDFs require OCR first.")
    return chunks


def index_object(key, name):
    with INDEX_LOCK:
        c = checked_collection()
        # Unique object keys are immutable; an existing index is safe to reuse.
        if c.get(where={"object_key": key}, limit=1, include=[])["ids"]:
            return len(c.get(where={"object_key": key}, include=[])["ids"])
        with tempfile.TemporaryDirectory() as tmp:
            local = str(Path(tmp) / "source.pdf")
            storage().fget_object(BUCKET, key, local)
            chunks = parse_pdf(local)
        embeddings = []
        for start in range(0, len(chunks), 16):
            embeddings.extend(create_embeddings([x[2] for x in chunks[start:start + 16]]))
        c.upsert(
            ids=[chunk_id(key, p, i) for p, i, _ in chunks],
            documents=[t for _, _, t in chunks],
            embeddings=embeddings,
            metadatas=[{"source": name, "object_key": key, "page": p, "chunk": i}
                       for p, i, _ in chunks],
        )
        log.info("Indexed %s: %d chunks", key, len(chunks))
        return len(chunks)


def fail(exc):
    log.exception("Request failed")
    if isinstance(exc, ValueError):
        return HTTPException(400, str(exc))
    if isinstance(exc, requests.Timeout):
        return HTTPException(504, "Ollama timed out. Check the model and server load.")
    if isinstance(exc, RuntimeError):
        return HTTPException(502, str(exc))
    return HTTPException(502, "A dependency failed. Check the application logs.")


@app.get("/")
def home():
    return FileResponse(ROOT / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/api/config")
def config():
    return {"bucket": BUCKET, "embedding_model": EMBEDDING_MODEL, "llm_model": LLM_MODEL,
            "max_pdf_mb": MAX_BYTES // (1024 * 1024), "collection": COLLECTION}


@app.get("/api/documents")
def documents():
    try:
        s = storage()
        ensure_bucket(s)
        c = checked_collection()
        objects = []
        for obj in s.list_objects(BUCKET, prefix=PREFIX, recursive=True):
            if obj.is_dir or not obj.object_name.lower().endswith(".pdf"):
                continue
            ids = c.get(where={"object_key": obj.object_name}, include=[])["ids"]
            objects.append({
                "key": obj.object_name, "filename": obj.object_name.rsplit("/", 1)[-1],
                "size": obj.size, "chunks": len(ids),
            })
        return {"documents": objects, "total_chunks": c.count()}
    except Exception as exc:
        raise fail(exc) from exc


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    key = None
    stored = False
    try:
        name = safe_filename(file.filename or "")
        key = PREFIX + uuid.uuid4().hex + "/" + name
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(tmp) / "upload.pdf"
            size = 0
            with local.open("wb") as out:
                while block := file.file.read(1024 * 1024):
                    size += len(block)
                    if size > MAX_BYTES:
                        raise ValueError("PDF exceeds the upload size limit.")
                    out.write(block)
            # Reject unreadable/non-PDF uploads before writing to AIStor.
            with pymupdf.open(local) as doc:
                if not doc.is_pdf:
                    raise ValueError("Only PDF documents are supported.")
            s = storage()
            ensure_bucket(s)
            s.fput_object(BUCKET, key, str(local), content_type="application/pdf")
            stored = True
        count = index_object(key, name)
        return {"filename": name, "key": key, "chunks": count}
    except Exception as exc:
        err = fail(exc)
        if stored:
            err.detail = f"PDF saved to AIStor, but indexing failed. Retry from Documents. {err.detail}"
        raise err from exc
    finally:
        file.file.close()


class IndexRequest(BaseModel):
    key: str = Field(min_length=1, max_length=512)


@app.post("/api/index")
def retry_index(body: IndexRequest):
    if not body.key.startswith(PREFIX) or not body.key.lower().endswith(".pdf"):
        raise HTTPException(400, "Invalid document key.")
    try:
        obj = storage().stat_object(BUCKET, body.key)
        if obj.size > MAX_BYTES:
            raise ValueError("PDF exceeds the upload size limit.")
        count = index_object(body.key, body.key.rsplit("/", 1)[-1])
        return {"chunks": count}
    except Exception as exc:
        raise fail(exc) from exc


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=3, ge=1, le=10)
    document_key: str | None = None


@app.post("/api/ask")
def ask(body: Question):
    try:
        question = body.question.strip()
        if not question:
            raise ValueError("Enter a question.")
        c = checked_collection()
        filters = {"object_key": body.document_key} if body.document_key else None
        count = len(c.get(where=filters, include=[])["ids"]) if filters else c.count()
        if not count:
            raise ValueError("Upload and index a PDF before asking a question.")
        args = {"query_embeddings": create_embeddings([question]),
                "n_results": min(body.top_k, count),
                "include": ["documents", "metadatas", "distances"]}
        if filters:
            args["where"] = filters
        result = c.query(**args)
        sources = [
            {"filename": meta["source"], "page": meta["page"], "text": text,
             "distance": round(float(distance), 4)}
            for text, meta, distance in zip(result["documents"][0],
                result["metadatas"][0], result["distances"][0])
        ]
        if not sources:
            return {"answer": "The answer could not be found in the provided documents.", "sources": []}
        data = ollama_post("/api/generate", {
            "model": LLM_MODEL, "prompt": build_prompt(question, sources),
            "stream": False, "keep_alive": "30m",
            "options": {"temperature": 0.1, "num_predict": 512},
        })
        return {"answer": data["response"], "sources": sources}
    except Exception as exc:
        raise fail(exc) from exc
