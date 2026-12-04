"""Module 2 – Indexing.

data/jobs.json ─► Document (1 JD) ─► chunks (~800 ký tự) ─► embedding 384-d ─► Qdrant (storage/)

Chạy:  python src/index.py           # upsert (chạy lại không bị trùng)
       python src/index.py --reset   # xóa collection rồi index lại (khi đổi chunk_size)
"""

import json
import sys
import uuid
from functools import lru_cache
from pathlib import Path

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

ROOT = Path(__file__).resolve().parent.parent
JOBS = ROOT / "data" / "jobs.json"
STORAGE = ROOT / "storage"
COLLECTION = "jobs"

EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
META_KEYS = ("job_id", "title", "company", "location", "salary", "source_url", "expired")


# ---------- các thành phần dùng chung (retriever.py cũng import) ----------
@lru_cache  # nạp model 1 lần / process
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},  # ||v|| = 1 -> cosine = dot product
    )


@lru_cache  # local mode: 1 process chỉ được mở storage/ MỘT lần -> dùng chung 1 client
def get_client() -> QdrantClient:
    # Local mode: Qdrant chạy ngay trong process, dữ liệu lưu ở thư mục storage/.
    # Mỗi lúc chỉ 1 process được mở thư mục này (có file lock).
    return QdrantClient(path=str(STORAGE))


# ---------- Bước 1: JD -> Document ----------
def load_documents() -> list[Document]:
    docs = []
    for job in json.loads(JOBS.read_text(encoding="utf-8")):
        docs.append(Document(
            page_content=job["description"],                 # phần được embed
            metadata={k: job.get(k) for k in META_KEYS},     # phần đi kèm, KHÔNG được embed
        ))
    return docs


# ---------- Bước 2: Document -> chunks ----------
def split_documents(docs: list[Document], chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n## ", "\n\n", "\n", ". ", " ", ""],  # ưu tiên cắt ở ranh giới section
    )
    chunks = []
    for doc in docs:
        m = doc.metadata
        for i, piece in enumerate(splitter.split_text(doc.page_content)):
            # Gắn header vào MỌI chunk: chunk thứ 3 của JD MoMo vẫn "biết" mình thuộc MoMo.
            header = f"[{m['title']} | {m['company']}]"
            chunks.append(Document(
                page_content=f"{header}\n{piece}",
                metadata={**m, "chunk_index": i},
            ))
    return chunks


def chunk_id(chunk: Document) -> str:
    # ID tất định: cùng (job_id, chunk_index) -> cùng UUID -> chạy lại thì GHI ĐÈ, không nhân bản.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{chunk.metadata['job_id']}:{chunk.metadata['chunk_index']}"))


# ---------- Bước 3: embed + lưu vào Qdrant ----------
def build_index(reset: bool = False, collection: str = COLLECTION,
                chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP) -> None:
    docs = load_documents()
    chunks = split_documents(docs, chunk_size, chunk_overlap)
    print(f"{len(docs)} JD -> {len(chunks)} chunks (chunk_size={chunk_size}, overlap={chunk_overlap})")

    embeddings = get_embeddings()
    dim = len(embeddings.embed_query("test"))
    client = get_client()

    if reset and client.collection_exists(collection):
        client.delete_collection(collection)
        print(f"Đã xóa collection '{collection}'")
    if not client.collection_exists(collection):
        client.create_collection(collection, vectors_config=VectorParams(size=dim, distance=Distance.COSINE))
        print(f"Tạo collection '{collection}' (dim={dim}, cosine)")

    before = client.count(collection).count
    store = QdrantVectorStore(client=client, collection_name=collection, embedding=embeddings)
    store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])  # embed + upsert
    after = client.count(collection).count
    print(f"[{collection}] points: {before} -> {after}")


if __name__ == "__main__":
    build_index(reset="--reset" in sys.argv)
