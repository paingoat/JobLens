"""Module 3 – Retrieval (chỉ tìm kiếm, CHƯA gọi LLM).

câu hỏi ─► embed (384-d) ─► Qdrant: cosine similarity (+ filter metadata) ─► top-k (chunk, score)

Chạy:  python src/retriever.py "MoMo yêu cầu kỹ năng gì?"
       python src/retriever.py "LangChain" -k 3 --company MoMo --no-expired
"""

import argparse
from functools import lru_cache

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client import models

from index import COLLECTION, get_client, get_embeddings


@lru_cache
def get_store(collection: str = COLLECTION) -> QdrantVectorStore:
    return QdrantVectorStore(client=get_client(), collection_name=collection, embedding=get_embeddings())


def build_filter(company: str | None = None, include_expired: bool = True) -> models.Filter | None:
    """Điều kiện trên payload. Key có tiền tố 'metadata.' vì LangChain lưu metadata trong payload['metadata']."""
    must, must_not = [], []
    if company:
        must.append(models.FieldCondition(key="metadata.company", match=models.MatchValue(value=company)))
    if not include_expired:
        must_not.append(models.FieldCondition(key="metadata.expired", match=models.MatchValue(value=True)))
    if not (must or must_not):
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def search(query: str, k: int = 5, company: str | None = None, include_expired: bool = True,
           collection: str = COLLECTION) -> list[tuple[Document, float]]:
    """Trả về top-k (chunk, cosine score), score cao = giống hơn."""
    return get_store(collection).similarity_search_with_score(
        query, k=k, filter=build_filter(company, include_expired))


def show(results: list[tuple[Document, float]], width: int = 90) -> None:
    for rank, (doc, score) in enumerate(results, 1):
        m = doc.metadata
        body = doc.page_content.split("\n", 1)[-1].replace("\n", " ")  # bỏ dòng header
        flag = " [expired]" if m.get("expired") else ""
        print(f"#{rank} score={score:.3f} | {m['company']} – {m['title']} (chunk {m['chunk_index']}){flag}")
        print(f"    {body[:width]}...")
        print(f"    {m['source_url']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("query")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--company")
    ap.add_argument("--no-expired", action="store_true")
    args = ap.parse_args()
    show(search(args.query, args.k, args.company, not args.no_expired))
