"""Phase 5 – hạn chế: lịch sử chat chỉ để HIỂN THỊ, retrieval không biết câu hỏi trước.

Chạy: python study/p5.py   (tắt Streamlit trước, vì Qdrant local khóa storage/; gọi API 2 lần)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from retriever import search

line = lambda t: print(f"\n{'=' * 20} {t} {'=' * 20}")

# Câu follow-up "Còn vị trí Senior thì sao?" phụ thuộc câu trước -> retriever chỉ thấy câu này.
turn1 = "MoMo yêu cầu kinh nghiệm làm việc cho vị trí Trainee không?"
turn2 = "Còn vị trí Senior thì sao?"
rewritten = "MoMo yêu cầu bao nhiêu năm kinh nghiệm cho vị trí Senior?"  # câu đã "tự đứng được"

for q in (turn1, turn2, rewritten):
    line(q)
    for d, s in search(q, k=5):
        print(f"  {s:.3f} | {d.metadata['company'][:12]:12} | {d.metadata['title'][:45]}")

# ---------- TODO b: query rewriting ----------
from langchain_core.prompts import ChatPromptTemplate  # noqa: E402

from rag import answer, get_llm  # noqa: E402

REWRITE = ChatPromptTemplate.from_messages([
    ("system", "Viết lại CÂU HỎI MỚI thành một câu hỏi độc lập, đủ nghĩa khi đọc một mình "
               "(thay đại từ / ý lược bỏ bằng thông tin từ LỊCH SỬ). Giữ nguyên ngôn ngữ. "
               "Không trả lời câu hỏi. Nếu câu hỏi đã độc lập thì giữ nguyên. Chỉ in ra câu hỏi."),
    ("human", "LỊCH SỬ:\n{history}\n\nCÂU HỎI MỚI: {question}"),
])


def rewrite(history: list[dict], question: str, max_turns: int = 4) -> str:
    """history = [{"role": "user"|"assistant", "content": ...}] (giống st.session_state.messages)."""
    if not history:
        return question  # lượt đầu: không cần gọi LLM
    recent = history[-2 * max_turns:]  # chỉ lấy vài lượt gần nhất -> prompt ngắn
    text = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in recent)
    return get_llm().invoke(REWRITE.invoke({"history": text, "question": question})).text.strip()


line("TODO b: rewrite + answer")
out1 = answer(turn1)
history = [{"role": "user", "content": turn1}, {"role": "assistant", "content": out1["answer"]}]
standalone = rewrite(history, turn2)
print(f"turn2 gốc   : {turn2}\nturn2 viết lại: {standalone}\n")
out2 = answer(standalone)
print(out2["answer"])
print("Nguồn:", [s["title"] for s in out2["sources"]])

# TODO (bạn tự làm):
#  a) Trong app, hỏi turn1 rồi turn2. Câu trả lời của turn2 có nói về MoMo Senior không?
#  b) So top-5 của turn2 và rewritten ở trên: retrieval khác nhau thế nào?
#     -> Cách sửa phổ biến: "query rewriting", tức là dùng LLM viết lại câu follow-up thành câu độc lập
#        (dựa vào lịch sử chat) TRƯỚC khi retrieve. Bạn thử viết hàm rewrite(history, question) bằng get_llm().
#  c) Trong app, đặt top-k = 1 rồi = 15 cho cùng một câu hỏi. Xem số token và chất lượng câu trả lời thay đổi ra sao.
