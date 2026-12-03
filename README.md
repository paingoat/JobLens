# JobLens – AI Job Description Assistant

Mini-project học RAG (learning-by-doing): thu thập Job Description AI/ML (Intern/Trainee/Fresher) từ các trang tuyển dụng Việt Nam, index vào Qdrant, tìm kiếm ngữ nghĩa và hỏi đáp bằng LLM.

```
sources.txt ─► ingest.py ─► data/jobs.json ─► index.py ─► Qdrant (storage/)
                                                              │
câu hỏi (VI/EN) ─► retriever.py ─► top-k chunks ─► rag.py (LLM) ─► câu trả lời + nguồn
                                                   app.py (Streamlit)
```

## Tiến độ

| Phase | Nội dung | Trạng thái |
|---|---|---|
| 0 | Setup môi trường, embedding model | ✅ |
| 1 | Ingestion: MoMo (`__NEXT_DATA__`), ITviec (JSON-LD JobPosting), fallback `data/manual/` | ✅ |
| 2 | Indexing: chunking, embedding, Qdrant | ⏳ |
| 3 | Retrieval: similarity search, top-k, metadata filter | ⏳ |
| 4 | Generation: prompt, citation, chống hallucination | ⏳ |
| 5 | UI Streamlit | ⏳ |
| 6 | Evaluation 5 câu hỏi | ⏳ |

## Tech stack
Python 3.11 · Requests + BeautifulSoup · LangChain · `paraphrase-multilingual-MiniLM-L12-v2` (CPU) · Qdrant local mode · OpenAI `gpt-6-luna` · Streamlit

## Chạy
```bash
conda activate research
pip install -r requirements.txt
cp .env.example .env          # điền OPENAI_API_KEY
python src/ingest.py          # -> data/jobs.json
```

## Cấu trúc
- `src/` – pipeline chính
- `study/` – script thí nghiệm theo từng phase
- `data/jobs.json` – JD đã thu thập (cache, dùng lại khi website thay đổi)

Dữ liệu JD được thu thập từ các tin tuyển dụng công khai, chỉ dùng cho mục đích học tập.
