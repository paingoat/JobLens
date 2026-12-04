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
| 2 | Indexing: RecursiveCharacterTextSplitter (800/100), MiniLM 384-d, Qdrant local, ID tất định (uuid5) | ✅ |
| 3 | Retrieval: cosine top-k, filter `metadata.company` / `expired`; đo Hit@5, MRR: chunk 800 (0.60) > 400 (0.44) | ✅ |
| 4 | Generation: `gpt-6-luna` (reasoning_effort=low), prompt chống bịa, trích dẫn [n] -> nguồn do code map từ metadata | ✅ |
| 5 | UI Streamlit: chat + lịch sử (`session_state`), slider top-k, lọc công ty, expander chunk + score | ✅ |
| 6 | Evaluation 5 câu hỏi (`eval.py`): retrieval recall, citation, số lạ (tự động) + correct (chấm tay) → `eval_results_k*.md` | ✅ |

## Tech stack
Python 3.11 · Requests + BeautifulSoup · LangChain · `paraphrase-multilingual-MiniLM-L12-v2` (CPU) · Qdrant local mode · OpenAI `gpt-6-luna` · Streamlit

## Chạy
```bash
conda activate research
pip install -r requirements.txt
cp .env.example .env          # điền OPENAI_API_KEY
python src/ingest.py          # -> data/jobs.json
python src/index.py           # -> storage/ (Qdrant); --reset để index lại từ đầu
python src/retriever.py "MoMo yêu cầu kỹ năng gì?" -k 5 --company MoMo
python src/rag.py "MoMo có yêu cầu kinh nghiệm không?" --show-prompt
python eval.py -k 5            # -> eval_results_k5.md
streamlit run app.py          # tắt app trước khi chạy lại src/index.py (Qdrant khóa storage/)
```

## Cấu trúc
- `src/` – pipeline chính
- `study/` – script thí nghiệm theo từng phase
- `data/jobs.json` – JD đã thu thập (cache, dùng lại khi website thay đổi)

## Lưu ý khi thu thập dữ liệu
- **Tin hết hạn trên ITviec trả HTTP `410 Gone`** nhưng body vẫn có đủ JD (trình duyệt hiển thị bình thường với nhãn *Expired*). `requests` + `raise_for_status()` coi 410 là lỗi, nên `fetch()` bỏ qua riêng mã này.
- Trang hết hạn **không còn JSON-LD `JobPosting`** (Google yêu cầu gỡ khi tin đóng) → `itviec_html()` parse thẳng HTML (`div.paragraph` + `h2`). Selector HTML dễ vỡ hơn JSON-LD nếu ITviec đổi giao diện.
- Mỗi JD có trường `expired` (bool) để lọc hoặc ghi chú ở bước retrieval/generation.
- `location` lấy từ HTML là tên không dấu (`Ho Chi Minh`), từ JSON-LD là có dấu (`Hồ Chí Minh`) → cần chuẩn hóa trước khi dùng làm metadata filter.
- File trong `data/manual/`: chỉ giữ URL gốc, bỏ tham số tracking (`?ta_source=...&u_sr_id=...`) vì repo public.

Dữ liệu JD được thu thập từ các tin tuyển dụng công khai, chỉ dùng cho mục đích học tập.
