"""Phase 3 – thí nghiệm retrieval: top-k, VI vs EN, filter, chunk 400 vs 800.

Chạy: python study/p3.py   (tắt Streamlit nếu đang mở storage/)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from index import build_index, get_client
from retriever import search, show

line = lambda t: print(f"\n{'=' * 20} {t} {'=' * 20}")

# 1) top-k: score giảm dần theo rank -> k lớn = thêm nhiều chunk "kém liên quan"
line("1. TOP-K")
q = "Yêu cầu kinh nghiệm với LangChain và vector database"
for k in (1, 3, 5, 10):
    scores = [f"{s:.2f}" for _, s in search(q, k=k)]
    print(f"k={k:2d}: {scores}")

# 2) Tiếng Việt vs tiếng Anh: cùng ý -> có lấy cùng chunk không?
line("2. VI vs EN")
for q in ["Yêu cầu chứng chỉ tiếng Anh như thế nào?", "What English certificate is required?"]:
    print(f"\nQ: {q}")
    show(search(q, k=3), width=70)

# 3) Filter metadata: lọc TRƯỚC khi xếp hạng (không phải lọc sau top-k)
line("3. FILTER")
q = "Kinh nghiệm fine-tuning LLM"
for kw in [{}, {"company": "MoMo"}, {"include_expired": False}]:
    titles = [f"{d.metadata['company'][:10]}/{d.metadata['title'][:22]}" for d, _ in search(q, k=5, **kw)]
    print(f"{str(kw):30} -> {titles}")

# 4) chunk_size 400 vs 800: đo bằng câu hỏi có đáp án
#    (câu hỏi, công ty, keyword chắc chắn nằm trong chunk đúng)
CASES = [
    ("MoMo yêu cầu những kỹ năng bắt buộc nào?",              "MoMo", "Must-have"),
    ("LangChain có phải yêu cầu bắt buộc tại MoMo không?",    "MoMo", "LangChain"),
    ("MoMo có yêu cầu kinh nghiệm làm việc không?",           "MoMo", "less than 2 years"),
    ("Vị trí nào cần kinh nghiệm triển khai vLLM?",           None,   "vLLM"),
    ("Which job requires vLLM experience?",                   None,   "vLLM"),
    ("Yêu cầu chứng chỉ tiếng Anh IELTS bao nhiêu?",          None,   "IELTS"),
    ("Công ty nào dùng vector database như Qdrant?",          None,   "Qdrant"),
    ("Có cần biết Docker không?",                             None,   "Docker"),
    ("Điểm GPA tối thiểu là bao nhiêu?",                      None,   "GPA"),
]


def first_hit(results, company, keyword):
    """Rank (1-based) của chunk đúng đầu tiên trong kết quả; None nếu không có."""
    for rank, (doc, _) in enumerate(results, 1):
        if keyword.lower() in doc.page_content.lower() and (company is None or doc.metadata["company"] == company):
            return rank
    return None


line("4. CHUNK 400 vs 800")
if not get_client().collection_exists("jobs_400"):
    build_index(collection="jobs_400", chunk_size=400, chunk_overlap=50)

print(f"{'câu hỏi':52} | rank@800 | rank@400")
summary = {}
for col in ("jobs", "jobs_400"):  # "jobs" = collection chính, chunk 800
    ranks = [first_hit(search(q, k=10, collection=col), c, kw) for q, c, kw in CASES]
    summary[col] = ranks
for (q, _, _), r8, r4 in zip(CASES, summary["jobs"], summary["jobs_400"]):
    print(f"{q[:52]:52} | {str(r8):>8} | {str(r4):>8}")
for col, ranks in summary.items():
    hit5 = sum(r is not None and r <= 5 for r in ranks) / len(ranks)
    mrr = sum(1 / r for r in ranks if r) / len(ranks)
    print(f"{col:9}: Hit@5 = {hit5:.2f} | MRR@10 = {mrr:.2f}")
