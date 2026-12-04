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

# TODO (bạn tự làm):
#  a) Trong app, hỏi turn1 rồi turn2. Câu trả lời của turn2 có nói về MoMo Senior không?
#  b) So top-5 của turn2 và rewritten ở trên: retrieval khác nhau thế nào?
#     -> Cách sửa phổ biến: "query rewriting", tức là dùng LLM viết lại câu follow-up thành câu độc lập
#        (dựa vào lịch sử chat) TRƯỚC khi retrieve. Bạn thử viết hàm rewrite(history, question) bằng get_llm().
#  c) Trong app, đặt top-k = 1 rồi = 15 cho cùng một câu hỏi. Xem số token và chất lượng câu trả lời thay đổi ra sao.
