"""Phase 2 – quan sát: Document -> chunk -> vector -> point trong Qdrant.

Chạy: python study/p2.py   (tắt Streamlit nếu đang mở storage/)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from transformers import AutoTokenizer

from index import COLLECTION, EMBED_MODEL, get_client, get_embeddings, load_documents, split_documents

line = lambda t: print(f"\n{'=' * 20} {t} {'=' * 20}")

# 1) Document: 1 JD
docs = load_documents()
doc = next(d for d in docs if d.metadata["title"] == "Trainee - AI Engineering")
line("1. DOCUMENT")
print("metadata    :", doc.metadata)
print("page_content:", len(doc.page_content), "ký tự ->", repr(doc.page_content[:150]), "...")

# 2) Chunk
chunks = split_documents(docs)
mine = [c for c in chunks if c.metadata["job_id"] == doc.metadata["job_id"]]
line(f"2. CHUNKS của JD này: {len(mine)}")
for c in mine:
    print(f"  #{c.metadata['chunk_index']} {len(c.page_content):4d} ký tự | {c.page_content.splitlines()[1][:70]!r}")
print("\nchunk #2 đầy đủ:\n" + mine[2].page_content)
# overlap thực tế giữa 2 chunk liền nhau (bỏ dòng header)
print()
body = [c.page_content.split("\n", 1)[1] for c in mine]
for i in range(len(body) - 1):
    a, b = body[i], body[i + 1]
    k = max((n for n in range(1, len(a)) if b.startswith(a[-n:])), default=0)
    print(f"overlap #{i}->#{i + 1}: {k:3d} ký tự")

# 3) Embedding
emb = get_embeddings()
vec = emb.embed_query(mine[2].page_content)
line("3. EMBEDDING")
print(f"len(vector) = {len(vec)} | 5 số đầu = {[round(x, 3) for x in vec[:5]]} | ||v|| = {sum(x*x for x in vec) ** .5:.3f}")

# 4) Giới hạn 128 token: phần nào của chunk thực sự được embed?
tok = AutoTokenizer.from_pretrained(EMBED_MODEL)
lens = [len(tok(c.page_content)["input_ids"]) for c in chunks]
over = sum(n > 128 for n in lens)
line("4. TOKEN vs max_seq_length=128")
print(f"token/chunk: min={min(lens)} | trung bình={sum(lens) // len(lens)} | max={max(lens)}")
print(f"{over}/{len(chunks)} chunks DÀI HƠN 128 token -> phần đuôi bị cắt khi embed")
ids = tok(mine[2].page_content)["input_ids"]
print("\nPhần model THẤY  :", repr(tok.decode(ids[1:127])[-120:]))
print("Phần model BỎ QUA:", repr(tok.decode(ids[127:-1])[:200]), "...")

# 5) Point thật trong Qdrant
client = get_client()
line("5. QDRANT")
print("collection:", client.get_collection(COLLECTION).config.params.vectors)
print("số points :", client.count(COLLECTION).count)
point = client.scroll(COLLECTION, limit=1, with_vectors=True)[0][0]
print("point.id      :", point.id)
print("point.vector  :", f"list[{len(point.vector)}]", [round(x, 3) for x in point.vector[:3]], "...")
print("point.payload :", {"page_content": point.payload["page_content"][:60] + "...", "metadata": point.payload["metadata"]})
client.close()

# 6) MINI-EXPERIMENT: đổi chunk_size -> bao nhiêu chunk, bao nhiêu bị cắt?
line("6. THỬ CHUNK_SIZE")
for size in (400, 800, 1500):
    cs = split_documents(docs, chunk_size=size, chunk_overlap=size // 8)
    ls = [len(tok(c.page_content)["input_ids"]) for c in cs]
    print(f"chunk_size={size:4d} -> {len(cs):3d} chunks | token TB={sum(ls) // len(ls):3d} | >128 token: {sum(n > 128 for n in ls)}/{len(cs)}")
