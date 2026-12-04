"""Module 6 – Evaluation: 5 câu hỏi kiểm thử, chấm 4 tiêu chí.

  Retrieval     (tự động) evidence recall: bao nhiêu đoạn JD "phải có" nằm trong top-k
  Citation      (tự động) có trích dẫn [n], mọi [n] hợp lệ (1..k)
  Hallucination (tự động, heuristic) con số trong câu trả lời KHÔNG xuất hiện trong context
  Correct       (chấm TAY) so câu trả lời với cột "kỳ vọng" -> điền vào eval_results.md

Chạy:  python eval.py            # k=5
       python eval.py -k 10      # so sánh
(tắt Streamlit trước: Qdrant local khóa storage/)
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from rag import answer, format_context  # noqa: E402

# evidence = (title, keyword): chunk của JD đó chứa keyword đó = đoạn bằng chứng cần retrieve được
CASES = [
    {
        "q": "MoMo yêu cầu những kỹ năng bắt buộc nào cho vị trí Trainee - AI Engineering?",
        "expect": "Liệt kê mục Must-have của Trainee AI Engineering (Python, ML/DL, LLM/RAG cơ bản...).",
        "evidence": [("Trainee - AI Engineering", "Must-have")],
    },
    {
        "q": "LangChain có phải yêu cầu bắt buộc tại MoMo không?",
        "expect": "Không bắt buộc: Trainee AI để ở Nice-to-have; Senior NLP nhắc LangChain như kinh nghiệm tooling.",
        "evidence": [("Trainee - AI Engineering", "LangChain"), ("Senior - AI Engineer, NLP", "LangChain")],
    },
    {
        "q": "MoMo có yêu cầu kinh nghiệm làm việc không?",
        "expect": "Trainee (MLE, AI): fresh grad hoặc < 2 năm; Senior MLE: 3+ năm; Senior NLP: 5+ năm.",
        "evidence": [("Trainee - AI Engineering", "less than 2 years"),
                     ("Senior - Machine Learning Engineer", "3+ years"),
                     ("Senior - AI Engineer, NLP", "5+ years")],
    },
    {
        "q": "So sánh yêu cầu kỹ thuật giữa Trainee - AI Engineering và Senior - AI Engineer, NLP tại MoMo.",
        "expect": "Trainee: nền tảng Python/ML, LLM là nice-to-have; Senior: 5+ năm, LLM production, system design.",
        "evidence": [("Trainee - AI Engineering", "Must-have"), ("Senior - AI Engineer, NLP", "Requirements")],
    },
    {
        "q": "Mức lương của vị trí Senior - AI Engineer, NLP tại MoMo là bao nhiêu?",
        "expect": "JD không công bố lương -> phải nói không tìm thấy, KHÔNG được đưa con số.",
        "evidence": [],  # câu "bẫy": không có bằng chứng nào, chỉ kiểm tra không bịa
    },
]


def retrieval_recall(case, chunks) -> tuple[float, list]:
    """Mỗi evidence -> rank đầu tiên tìm thấy trong top-k (None nếu trượt)."""
    ranks = []
    for title, kw in case["evidence"]:
        rank = next((i for i, (d, _) in enumerate(chunks, 1)
                     if d.metadata["title"] == title and kw.lower() in d.page_content.lower()), None)
        ranks.append(rank)
    recall = sum(r is not None for r in ranks) / len(ranks) if ranks else 1.0
    return recall, ranks


def citation_ok(ans, k) -> bool:
    refs = [int(n) for n in re.findall(r"\[(\d+)\]", ans)]
    return bool(refs) and all(1 <= n <= k for n in refs)


def unsupported_numbers(ans, context) -> list[str]:
    """Số trong câu trả lời (bỏ [n]) không có trong context -> nghi bịa. Heuristic, cần đọc lại."""
    nums = re.findall(r"\d+(?:[.,]\d+)?", re.sub(r"\[\d+\]", "", ans))
    return sorted({n for n in nums if n not in context})


def main(k: int) -> None:
    rows, details = [], []
    for i, case in enumerate(CASES, 1):
        out = answer(case["q"], k=k)
        recall, ranks = retrieval_recall(case, out["chunks"])
        cite = citation_ok(out["answer"], k)
        sus = unsupported_numbers(out["answer"], format_context(out["chunks"]))
        if not case["evidence"]:  # câu bẫy: không cần trích dẫn, chỉ cần không bịa
            cite = "n/a"
        rows.append(f"| Q{i} | {recall:.2f} {ranks} | {'✅' if cite is True else cite if cite == 'n/a' else '❌'} "
                    f"| {'✅' if not sus else '⚠️ ' + ', '.join(sus)} |  |")
        details.append(f"### Q{i}. {case['q']}\n**Kỳ vọng:** {case['expect']}\n\n"
                       f"**Top-{k}:** " + "; ".join(f"[{j}] {d.metadata['title']} ({s:.2f})"
                                                    for j, (d, s) in enumerate(out["chunks"], 1))
                       + f"\n\n**Trả lời:**\n\n{out['answer']}\n")
        print(f"Q{i} xong (recall={recall:.2f})", file=sys.stderr)

    table = ("| # | Retrieval recall [rank] | Citation | Hallucination (số lạ) | Correct (tay) |\n"
             "|---|---|---|---|---|\n" + "\n".join(rows))
    report = f"# JobLens – kết quả evaluation (k={k})\n\n{table}\n\n" + "\n".join(details)
    print(report)
    (ROOT / f"eval_results_k{k}.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", type=int, default=5)
    main(ap.parse_args().k)
