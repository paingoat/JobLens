"""Module 5 – Streamlit UI cho JobLens.

Chạy:  streamlit run app.py
Lưu ý: Qdrant local khóa storage/ -> tắt app trước khi chạy src/index.py.

Streamlit chạy LẠI TOÀN BỘ file này mỗi lần người dùng tương tác (gõ, kéo slider...).
  -> st.session_state: giữ lịch sử chat giữa các lần chạy lại
  -> @st.cache_resource: chỉ nạp model / mở Qdrant MỘT lần cho cả server
"""

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rag import answer, get_llm  # noqa: E402
from retriever import get_store  # noqa: E402


@st.cache_resource(show_spinner="Đang nạp embedding model + Qdrant...")
def warm_up():
    get_store()  # embeddings + client (đã lru_cache bên trong, cache_resource để chắc chắn chỉ 1 lần/server)
    get_llm()
    return True


@st.cache_data
def companies() -> list[str]:
    jobs = json.loads((ROOT / "data" / "jobs.json").read_text(encoding="utf-8"))
    return sorted({j["company"] for j in jobs})


def render_details(out: dict) -> None:
    """Nguồn trích dẫn + chunk đã truy xuất (để kiểm tra LLM có bám context không)."""
    if out["sources"]:
        st.markdown("**Nguồn:**\n" + "\n".join(
            f"- [{s['title']} – {s['company']}]({s['url']}) {s['refs']}" for s in out["sources"]))
    with st.expander(f"🔎 {len(out['chunks'])} chunk được truy xuất"):
        for i, (doc, score) in enumerate(out["chunks"], 1):
            m = doc.metadata
            flag = " · ⚠️ hết hạn" if m.get("expired") else ""
            st.markdown(f"**[{i}] score={score:.3f}** · {m['title']} – {m['company']} (chunk {m['chunk_index']}){flag}")
            st.text(doc.page_content.split("\n", 1)[-1])
    u = out["usage"]
    st.caption(f"tokens: in={u['input_tokens']} · out={u['output_tokens']}")


st.set_page_config(page_title="JobLens", page_icon="🔍")
st.title("🔍 JobLens")
st.caption("Hỏi đáp về Job Description AI/ML – câu trả lời chỉ dựa trên JD đã thu thập, kèm trích dẫn.")

with st.sidebar:
    k = st.slider("top-k (số chunk đưa vào context)", 1, 15, 5)
    company = st.selectbox("Lọc công ty", ["(tất cả)"] + companies())
    if st.button("Xóa lịch sử"):
        st.session_state.messages = []

warm_up()
if "messages" not in st.session_state:
    st.session_state.messages = []  # [{"role", "content", "out"?}]

# Vẽ lại lịch sử (mỗi lần rerun màn hình trắng lại từ đầu)
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "out" in msg:
            render_details(msg["out"])

if question := st.chat_input("VD: MoMo yêu cầu kinh nghiệm làm việc không?"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Đang truy xuất + sinh câu trả lời..."):
            out = answer(question, k=k, company=None if company == "(tất cả)" else company)
        st.markdown(out["answer"])
        render_details(out)
    st.session_state.messages.append({"role": "assistant", "content": out["answer"], "out": out})
