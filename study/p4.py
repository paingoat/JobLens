"""Phase 4 – thí nghiệm generation: k ảnh hưởng câu trả lời, prompt có/không có luật chống bịa.

Chạy: python study/p4.py   (gọi API ~6 lần)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from langchain_core.prompts import ChatPromptTemplate

from rag import answer, format_context, get_llm
from retriever import search

line = lambda t: print(f"\n{'=' * 20} {t} {'=' * 20}")

# 1) Retrieval quyết định generation: Q2 với k=5 vs k=10
line("1. Q2 với k=5 và k=10")
q = "LangChain có phải yêu cầu bắt buộc tại MoMo không?"
for k in (5, 10):
    out = answer(q, k=k)
    has = any("langchain" in d.page_content.lower() for d, _ in out["chunks"])
    print(f"\n--- k={k} | context có chữ 'LangChain'? {has} | tokens in={out['usage']['input_tokens']}")
    print(out["answer"])

# 2) Prompt "ngây thơ" (không luật) vs prompt RAG (có luật)
NAIVE = ChatPromptTemplate.from_messages([
    ("human", "Dựa vào thông tin sau:\n{context}\n\nTrả lời câu hỏi: {question}"),
])
line("2. NAIVE vs STRICT prompt")
for q in ["Mức lương của vị trí Senior - AI Engineer, NLP tại MoMo là bao nhiêu?",
          "Làm Trainee AI Engineering ở MoMo thì lương khoảng bao nhiêu một tháng?"]:
    results = search(q, k=5)
    naive = get_llm().invoke(NAIVE.invoke({"context": format_context(results), "question": q})).text
    strict = answer(q, k=5)["answer"]
    print(f"\nQ: {q}\n--- NAIVE:\n{naive}\n--- STRICT:\n{strict}")

# TODO (bạn tự làm):
#  a) Đọc câu trả lời NAIVE: có con số nào KHÔNG xuất hiện trong context không? Đó là hallucination.
#  b) Xóa quy tắc 4 (must-have vs nice-to-have) trong SYSTEM của src/rag.py, hỏi lại Q2 với -k 10.
#     LLM còn phân biệt "bắt buộc" và "ưu tiên" không?
#  c) NAIVE vẫn không bịa lương. Giả thuyết: dòng "lương: không ghi trong dữ liệu" trong format_context()
#     đã "nói hộ" LLM. Xóa phần lương khỏi head trong format_context() rồi chạy lại mục 2 -> NAIVE có bịa không?
