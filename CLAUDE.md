# JobLens – AI Job Description Assistant (RAG)

Project học tập (learning-by-doing): thu thập JD → index vào Qdrant → retrieval → generation → Streamlit → evaluation.
Claude đóng vai mentor: làm từng phase nhỏ, giải thích, chạy cho người dùng xem kết quả trung gian, giao mini-experiment, rồi **dừng chờ xác nhận** trước khi sang phase tiếp theo. Trao đổi bằng tiếng Việt.

## Môi trường
- Luôn dùng conda env `research` (Python 3.11): `/home/paingoat/miniconda3/envs/research/bin/python`. Không dùng Python hệ thống.
- Trước khi cài package mới, chạy `pip install --dry-run`. Nếu pip định thay đổi torch, transformers hay numpy thì tạo env conda riêng cho project thay vì cài vào `research`.
- Embedding chạy trên CPU: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 chiều, max_seq_length = 128 token).
- LLM: `openai:gpt-6-luna` qua `init_chat_model`; key nằm trong `.env` (`OPENAI_API_KEY`). Không đọc, in ra hay commit `.env`.

## Cấu trúc
- `src/ingest.py` → `data/jobs.json`; `src/index.py` → `storage/` (Qdrant local mode); `src/retriever.py`; `src/rag.py`; `app.py` (Streamlit); `eval.py`.
- `sources.txt`: danh sách URL; `data/manual/*.md|*.txt`: JD nhập tay (fallback).
- `study/`: **thư mục học tập của người dùng**, chứa các script thí nghiệm theo phase (`p0.py`, `p1.py`, …).
  - Mini-experiment của mỗi phase nên viết thành `study/pN.py` (hoặc `study/pN_<chủ_đề>.py`) để người dùng tự chạy và tự sửa.
  - Không sửa hay ghi đè file người dùng đã viết trong `study/` khi chưa được yêu cầu.
  - Code chính trong `src/` không được import từ `study/`.

## Quy ước
- Code tối giản, dễ đọc; dùng API LangChain hiện hành (`langchain_huggingface`, `langchain_qdrant.QdrantVectorStore`, `langchain_text_splitters`, LCEL), không dùng `RetrievalQA` hay các class đã deprecated.
- Qdrant local khóa thư mục `storage/` theo process: phải tắt Streamlit trước khi chạy `src/index.py`.
- Scraping: gửi request tuần tự, mỗi request cách nhau khoảng 1 giây, không vượt anti-bot, không thu thập dữ liệu cá nhân (ví dụ trường `reportTo` của MoMo).
- HTTP 410 ở ITviec = tin hết hạn, body vẫn còn JD nhưng mất JSON-LD: không coi là lỗi, parse HTML và đặt `expired=True` (chi tiết ở README, mục "Lưu ý khi thu thập dữ liệu").
- Không dùng Docker, auth hay hạ tầng production.

## Git
- Remote public: https://github.com/paingoat/JobLens (branch `main`).
- Cuối mỗi phase: cập nhật bảng tiến độ trong README, commit `Phase N: ...`, push lên `origin main`.
