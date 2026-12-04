# JobLens – Plan v2 (RAG hỏi đáp Job Description)

## Context
Bạn chuẩn bị ứng tuyển **MoMo – Trainee AI Engineering**. Mục tiêu là học RAG qua thực hành (khoảng 60 phút): thu thập JD → index vào Qdrant → retrieval → generation bằng GPT-6 Luna → Streamlit → evaluation. Làm theo từng phase: tôi giải thích, viết code tối giản, chạy cho bạn xem kết quả trung gian, giao một mini-experiment, rồi **dừng chờ bạn xác nhận** trước khi sang phase tiếp theo.

## Môi trường (đã kiểm tra)
- Thư mục `JobLens/` đang trống.
- Dùng **conda env `research`** (Python 3.11.18), không dùng Python hệ thống.
  - Đã có: torch 2.11.0+cu128, transformers 5.22.1, numpy 2.4.6, requests, beautifulsoup4 4.15, python-dotenv 1.2.4.
  - Cần cài thêm: `langchain`, `langchain-core`, `langchain-text-splitters`, `langchain-huggingface`, `langchain-qdrant`, `qdrant-client`, `sentence-transformers`, `langchain-openai`, `streamlit`. Bonus: `langgraph`, `mcp`.
  - **Bảo vệ env `research`:** chạy `pip install --dry-run` trước. Nếu pip định nâng hoặc hạ torch, transformers hay numpy thì dừng lại hỏi bạn. Mọi lệnh dùng `conda run -n research ...` hoặc `/home/paingoat/miniconda3/envs/research/bin/python`.
  - Embedding chạy trên CPU (`model_kwargs={"device": "cpu"}`) dù torch là bản CUDA.
- LLM: **OpenAI `gpt-6-luna`** qua `init_chat_model("openai:gpt-6-luna")`. Key đặt trong `.env` với tên `OPENAI_API_KEY`, bạn tự điền và tôi không đọc. Có thể thử `reasoning_effort="low"` để trả lời nhanh hơn.

## Nguồn dữ liệu (đã thử, đều lấy được bằng requests + BS4, không cần login, không bị chặn anti-bot)
| Nguồn | Cách lấy | Ghi chú |
|---|---|---|
| **MoMo** `momo.careers/momo-talent` | HTML render sẵn từ server (SSR); JSON `__NEXT_DATA__` có `pageProps.talentJobs[]` gồm `jobTitle` và `subdirectory` | Lọc theo regex AI/ML/NLP |
| **MoMo chi tiết** `momo.careers/jobs/{subdirectory}` | `pageProps.dataJobDetail`: `jobDesc`, `jobResp`, `jobRequire` (HTML), `locationPostJob`, `jobType` | Có *Trainee - AI Engineering*, *Trainee - Machine Learning Engineering*, *Senior - AI Engineer, NLP*… **Chỉ giữ các field cần thiết** (bỏ `reportTo` vì là tên nhân viên) |
| **ITviec / TopCV** (trang chi tiết job) | JSON-LD `@type: JobPosting` (`title`, `hiringOrganization.name`, `jobLocation`, `description`, `baseSalary`) | Ví dụ: ITviec *AI Engineer Intern*, TopCV *AI Automation Engineer*. robots.txt không cấm `/it-jobs/` và `/viec-lam/` |
| Fallback | `data/manual/*.md\|*.txt` (front-matter: title, company, location, url) | Dùng khi website thay đổi |

Đã thử nhưng bỏ: VietnamWorks và Glints (danh sách job tải phía trình duyệt), TopDev và CareerViet (khó lấy link, không đáng tốn thời gian). Chrome extension **không cần** cho việc thu thập. Ở Phase 1 có thể dùng nó (tùy chọn) để bạn tự mở DevTools và xem `__NEXT_DATA__` và JSON-LD.

Mục tiêu dữ liệu: **8–10 JD**, gồm 5–6 của MoMo (AI, ML, NLP, Data Science, ở cả cấp Trainee lẫn Senior để so sánh) và 2–4 từ ITviec hoặc TopCV. Gửi request lần lượt, mỗi request cách nhau khoảng 1 giây, User-Agent chung chung.

## Cấu trúc repo
```
data/manual/  data/jobs.json   storage/ (Qdrant, gitignored)
src/ingest.py  src/index.py  src/retriever.py  src/rag.py
app.py  eval.py  sources.txt  requirements.txt  .env.example  .gitignore  README.md
```
`sources.txt`: mỗi dòng một URL. Riêng `momo-talent` được hiểu là trang danh sách, cần mở rộng ra các job chi tiết.

## Các phase
**Phase 0 – Setup (5')**: kiểm tra dry-run, `pip install` vào env `research`, tạo khung repo, `.env.example`, `.gitignore` (`.env`, `storage/`), `git init`. Kiểm tra: import được các package và tải model embedding (khoảng 470 MB).

**Phase 1 – Ingestion (10')**, file `src/ingest.py`
- `fetch(url)` → `parse_momo_list`, `parse_momo_detail`, `parse_jsonld_jobposting`, `load_manual()` → chuẩn hóa thành `{job_id, title, company, location, description, source_url, scraped_at}`. Thêm `salary` nếu có, phục vụ câu hỏi kiểm thử 5.
- `job_id = sha1(source_url)[:12]`. Chuyển HTML sang text bằng `BeautifulSoup.get_text("\n")`.
- Ghi ra `data/jobs.json`. Nếu một URL lỗi thì ghi log rồi bỏ qua, không để cả pipeline dừng.
- Xem kết quả: in 1 JD và đếm số JD theo company. Mini-experiment: thêm 1 JD bằng file `.md`.

**Phase 2 – Indexing (12')**, file `src/index.py`
- `Document(page_content=f"{title}\n{company}\n\n{description}", metadata={...})`, sau đó dùng `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)`.
- `HuggingFaceEmbeddings("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")` → vector 384 chiều.
- `QdrantClient(path="storage")`, collection `jobs` dùng `VectorParams(384, Distance.COSINE)`, sau đó `QdrantVectorStore(...).add_documents(chunks, ids=uuid5(job_id:chunk_idx))` để chạy lại không bị trùng.
- Xem kết quả: 1 Document, 1 chunk, `len(vec)`, 1 point thô lấy bằng `client.scroll()`, số point trước và sau khi chạy lại.
- Bài học chính: model có `max_seq_length = 128` token, còn chunk 800 ký tự dài khoảng 170–200 token, nên phần đuôi chunk bị cắt khi embed. Tôi sẽ in số token cho bạn thấy. Mini-experiment: thử chunk_size 400, 800 và 1500.

**Phase 3 – Retrieval (8')**, file `src/retriever.py`
- `search(query, k=5, company=None)`, gọi `similarity_search_with_score` với `filter=models.Filter(must=[FieldCondition(key="metadata.company", match=MatchValue(...))])`.
- Chạy được từ CLI, in bảng gồm score, title, company và đoạn đầu chunk. Mini-experiment: đổi top-k; so câu hỏi tiếng Việt với tiếng Anh; bật và tắt filter.

**Phase 4 – Generation (10')**, file `src/rag.py`
- `ChatPromptTemplate`: chỉ dùng CONTEXT; trích dẫn theo dạng `[title – company](url)`; nếu thiếu thông tin thì nói rõ "Không có trong dữ liệu"; trả lời bằng ngôn ngữ của câu hỏi.
- Context được đánh số `[1]..[k]`, mỗi mục kèm title, company, url. Pipeline: `prompt | llm` (LCEL), không dùng `RetrievalQA`.
- `answer(query, k)` trả về `{answer, sources, chunks}`. Xem kết quả: in prompt đầy đủ gửi cho LLM. Mini-experiment: bỏ ràng buộc trong prompt rồi hỏi về lương để xem LLM có bịa không.

**Phase 5 – UI (8')**, file `app.py`
- Dùng `st.chat_input`, lịch sử chat lưu trong `st.session_state`, `st.sidebar.slider("top-k")`, `st.selectbox` lọc theo company, `st.expander` hiển thị chunk kèm score.
- `@st.cache_resource` cho embeddings và vector store.
- Lưu ý: Qdrant local khóa thư mục `storage/`, nên phải tắt app trước khi chạy lại `index.py`.

**Phase 6 – Evaluation (7')**, file `eval.py`
- Chạy 5 câu hỏi (câu 4: so sánh *Trainee - AI Engineering* với *Senior - AI Engineer, NLP*; câu 5: hỏi lương một JD MoMo không công bố lương).
- In ra bảng Markdown gồm câu hỏi, các title được retrieve, câu trả lời và nguồn. Bạn tự chấm 4 cột: Retrieval / Correct / Citation / Hallucination.

**Bonus** (chỉ khi còn thời gian): LangGraph với các bước retrieve → grade → generate, hoặc rewrite rồi retrieve lại (tối đa 2 lần); MCP `search_jobs` dùng FastMCP với stdio, đăng ký bằng `claude mcp add`; re-rank bằng cross-encoder.

## Verification
1. `python src/ingest.py` → `data/jobs.json` có ít nhất 8 JD, trong đó có *Trainee - AI Engineering*.
2. `python src/index.py` chạy 2 lần → số point không đổi.
3. `python src/retriever.py "MoMo yêu cầu kỹ năng gì cho trainee AI?"` → top-5 có chunk của MoMo Trainee.
4. `python src/rag.py "..."` → câu trả lời có link `momo.careers/jobs/...`; hỏi về lương thì trả lời là không có thông tin.
5. `streamlit run app.py` → chat chạy được, xem được chunk và score.
6. `python eval.py` → in ra bảng 5 câu hỏi.
