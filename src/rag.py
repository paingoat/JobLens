"""Module 4 – Generation (RAG = Retrieval + Augmented prompt + Generation).

câu hỏi ─► retriever.search() ─► top-k chunks ─► format_context() đánh số [1]..[k]
        ─► prompt (system: luật chống bịa + context + câu hỏi) ─► LLM ─► câu trả lời có [n]
        ─► sources: map [n] -> (title, company, url) do CODE tạo, không để LLM tự viết URL

Chạy:  python src/rag.py "MoMo có yêu cầu kinh nghiệm làm việc không?"
       python src/rag.py "..." -k 10 --company MoMo --show-prompt
"""

import argparse
import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

from retriever import search

load_dotenv(Path(__file__).resolve().parent.parent / ".env")
LLM_MODEL = os.getenv("LLM_MODEL", "openai:gpt-6-luna")

SYSTEM = """Bạn là trợ lý phân tích Job Description (JD) tuyển dụng.

QUY TẮC BẮT BUỘC:
1. CHỈ dùng thông tin trong CONTEXT bên dưới. Không dùng kiến thức bên ngoài, không suy đoán.
2. Mỗi ý phải kèm trích dẫn [n] trỏ tới đoạn context đã dùng, ví dụ: "Cần Python [2]".
3. Nếu CONTEXT không đủ để trả lời (toàn bộ hoặc một phần), nói rõ:
   "Không tìm thấy trong các đoạn JD được truy xuất" cho phần đó. Tuyệt đối không bịa con số.
   (CONTEXT chỉ là vài đoạn trích, không phải toàn bộ JD -> đừng khẳng định JD "không yêu cầu" điều gì.)
4. Phân biệt rõ yêu cầu BẮT BUỘC (must-have, required) và ƯU TIÊN (nice-to-have, preferred, plus).
5. Ghi rõ tên vị trí và công ty khi nói về một JD. Nếu đoạn context ghi "TIN ĐÃ HẾT HẠN", hãy nhắc điều đó.
6. Trả lời bằng ngôn ngữ của câu hỏi (câu hỏi tiếng Việt -> trả lời tiếng Việt), ngắn gọn, dùng gạch đầu dòng."""

PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM),
    ("human", "CONTEXT:\n{context}\n\nCÂU HỎI: {question}"),
])


@lru_cache
def get_llm():
    # temperature không chỉnh được với model reasoning (chỉ nhận mặc định = 1)
    return init_chat_model(LLM_MODEL, reasoning_effort="low")


def format_context(results: list[tuple[Document, float]]) -> str:
    """Mỗi chunk thành 1 khối đánh số; metadata được viết thành TEXT để LLM đọc được."""
    blocks = []
    for i, (doc, _) in enumerate(results, 1):
        m = doc.metadata
        head = f"[{i}] {m['title']} – {m['company']} | {m['location']} | lương: {m.get('salary') or 'không ghi trong dữ liệu'}"
        if m.get("expired"):
            head += " | TIN ĐÃ HẾT HẠN"
        body = doc.page_content.split("\n", 1)[-1]  # bỏ dòng header [title | company] (đã có ở trên)
        blocks.append(f"{head}\n{body}")
    return "\n\n---\n\n".join(blocks)


def cited_sources(answer: str, results: list[tuple[Document, float]]) -> list[dict]:
    """Lấy các [n] LLM thực sự dùng -> danh sách nguồn (gộp theo JD). URL lấy từ metadata, không từ LLM."""
    used = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 1 <= int(n) <= len(results)})
    sources = {}
    for n in used:
        m = results[n - 1][0].metadata
        src = sources.setdefault(m["source_url"], {"title": m["title"], "company": m["company"],
                                                   "url": m["source_url"], "refs": []})
        src["refs"].append(n)
    return list(sources.values())


def answer(question: str, k: int = 5, company: str | None = None) -> dict:
    results = search(question, k=k, company=company)           # 1. Retrieval
    messages = PROMPT.invoke({"context": format_context(results),  # 2. Augment
                              "question": question})
    response = get_llm().invoke(messages)                       # 3. Generation
    return {
        "answer": response.text,
        "sources": cited_sources(response.text, results),
        "chunks": results,
        "prompt": messages,
        "usage": response.usage_metadata,
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--company")
    ap.add_argument("--show-prompt", action="store_true")
    args = ap.parse_args()

    out = answer(args.question, args.k, args.company)
    if args.show_prompt:
        for msg in out["prompt"].to_messages():
            print(f"===== {msg.type.upper()} =====\n{msg.content}\n")
    print("===== ANSWER =====\n" + out["answer"])
    print("\n===== SOURCES =====")
    for s in out["sources"]:
        print(f"- {s['title']} – {s['company']} {s['refs']}: {s['url']}")
    u = out["usage"]
    print(f"\n(tokens: in={u['input_tokens']} out={u['output_tokens']})")
