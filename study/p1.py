"""Phase 1 – mini-experiment: soi dữ liệu đã thu thập.

Chạy: python study/p1.py
"""
import json
import re

jobs = json.load(open("data/jobs.json", encoding="utf-8"))

# 1) Độ dài description -> ảnh hưởng số chunk ở Phase 2
for j in jobs:
    print(f"{len(j['description']):5d} chars | {j['company'][:12]:12} | {j['title'][:50]}")

# 2) "Ground truth" thủ công: JD nào nhắc tới keyword?
#    Đây chính là đáp án để chấm hệ thống RAG ở Phase 6.
for kw in ["LangChain", "Qdrant", "PyTorch", "salary|lương", "experience"]:
    hits = [j["title"] for j in jobs if re.search(kw, j["description"], re.I)]
    print(f"\n{kw!r}: {len(hits)} JD -> {hits}")

# TODO (bạn tự làm):
#  a) Fallback: mở 1 JD trên TopCV bằng trình duyệt (bị Cloudflare chặn khi scrape),
#     copy nội dung vào data/manual/topcv_<ten>.md với front-matter:
#         ---
#         title: ...
#         company: ...
#         location: ...
#         url: https://www.topcv.vn/viec-lam/...
#         ---
#         <nội dung JD>
#     rồi chạy lại: python src/ingest.py  -> phải thấy dòng [manual]
#  b) Cache: sửa 1 URL ITviec trong sources.txt thành URL sai -> chạy ingest
#     -> quan sát [fail] ... -> 'bỏ qua'. Vì sao không 'dùng cache'? (gợi ý: cache tra theo key nào?)
