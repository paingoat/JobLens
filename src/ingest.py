"""Module 1 – Data Ingestion.

sources.txt + data/manual/*  ──►  data/jobs.json  (list các JD đã chuẩn hóa)

Ba cách lấy dữ liệu, thử theo thứ tự:
  1. MoMo careers: Next.js render sẵn dữ liệu vào <script id="__NEXT_DATA__"> (JSON).
  2. Trang có JSON-LD schema.org "JobPosting" (ITviec, TopCV, ...): JSON chuẩn cho Google Jobs.
     Tin hết hạn: ITviec trả HTTP 410 Gone (trình duyệt vẫn hiện trang) và gỡ JSON-LD
     -> parse JD từ HTML, gắn expired=True.
  3. Fallback: file .md/.txt trong data/manual/.
Nếu một URL lỗi -> giữ bản cũ trong jobs.json (nếu có), không làm hỏng cả pipeline.
"""

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "sources.txt"
MANUAL_DIR = ROOT / "data" / "manual"
OUT = ROOT / "data" / "jobs.json"

HEADERS = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/142.0 Safari/537.36"}
AI_TITLE = re.compile(r"AI Engineer|Machine Learning|NLP", re.I)  # lọc job MoMo liên quan


# ---------- helpers ----------
def fetch(url: str) -> requests.Response:
    time.sleep(1)  # lịch sự với server
    r = requests.get(url, headers=HEADERS, timeout=20)
    if r.status_code != 410:  # 410 Gone = tin đã hết hạn nhưng body vẫn còn JD -> không coi là lỗi
        r.raise_for_status()
    if "Just a moment..." in r.text[:2000]:
        raise RuntimeError("bị chặn bởi anti-bot (Cloudflare)")
    return r


BLOCK_TAGS = ["p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"]


def html_to_text(html: str) -> str:
    """HTML -> text thuần: xuống dòng ở thẻ block (p, li, ...), KHÔNG ở thẻ inline (span, strong)."""
    soup = BeautifulSoup(html or "", "html.parser")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    for tag in soup.find_all(BLOCK_TAGS):
        if tag.name == "li":
            tag.insert_before("- ")
        tag.insert_after("\n")
    lines = (re.sub(r"\s+", " ", line).strip() for line in soup.get_text().splitlines())
    return "\n".join(line for line in lines if line and line != "-")


def make_job(title, company, location, description, url, salary=None, expired=False) -> dict:
    return {
        "job_id": hashlib.sha1(url.encode()).hexdigest()[:12],  # ổn định theo URL
        "title": title.strip(),
        "company": company.strip(),
        "location": location.strip(),
        "salary": salary,  # None = JD không công bố
        "description": description.strip(),
        "source_url": url,
        "expired": expired,  # True = tin đã đóng (vẫn giữ để học, có thể lọc khi retrieval)
        "scraped_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def next_data(html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    return json.loads(soup.find("script", id="__NEXT_DATA__").string)["props"]["pageProps"]


# ---------- 1. MoMo ----------
def momo_list(url: str) -> list[str]:
    """Trang momo-talent -> URL chi tiết của các job AI/ML."""
    jobs = next_data(fetch(url).text)["talentJobs"]
    return [f"https://momo.careers/jobs/{j['subdirectory']}" for j in jobs if AI_TITLE.search(j["jobTitle"])]


def momo_detail(url: str) -> dict:
    d = next_data(fetch(url).text)["dataJobDetail"]
    sections = [("Job Description", d.get("jobDesc")),
                ("Responsibilities", d.get("jobResp")),
                ("Requirements", d.get("jobRequire"))]
    desc = "\n\n".join(f"## {name}\n{html_to_text(html)}" for name, html in sections if html)
    location = (d.get("locationPostJob") or "").replace(",", ", ")
    return make_job(d["jobTitle"], "MoMo", location, desc, url)


# ---------- 2. JSON-LD JobPosting ----------
def jsonld_job(url: str) -> dict:
    r = fetch(url)
    expired = r.status_code == 410
    soup = BeautifulSoup(r.text, "html.parser")
    for tag in soup.find_all("script", type="application/ld+json"):
        try:
            data = json.loads(tag.string or "")
        except json.JSONDecodeError:
            continue
        for item in data if isinstance(data, list) else [data]:
            if item.get("@type") == "JobPosting":
                return make_job(item["title"],
                                item.get("hiringOrganization", {}).get("name", ""),
                                _location(item.get("jobLocation")),
                                html_to_text(item.get("description", "")),
                                url,
                                _salary(item.get("baseSalary")),
                                expired)
    if "itviec.com" in url:  # tin hết hạn không còn JSON-LD -> đọc thẳng HTML
        return itviec_html(soup, url, expired)
    raise ValueError("không tìm thấy JSON-LD JobPosting")


def itviec_html(soup: BeautifulSoup, url: str, expired: bool) -> dict:
    """Parse trang ITviec từ HTML: mỗi mục JD là một div.paragraph có tiêu đề h2."""
    sections = []
    for div in soup.select("div.paragraph"):
        h2 = div.find("h2")
        if h2:
            name = h2.extract().get_text(" ", strip=True)
            sections.append(f"## {name}\n{html_to_text(str(div))}")
    if not sections:
        raise ValueError("không tìm thấy JSON-LD lẫn nội dung JD trong HTML")
    company = soup.select_one("div.employer-name")
    # địa chỉ đầy đủ "..., Long Binh, Ho Chi Minh" -> lấy phần cuối (thành phố)
    cities = {a.get_text(strip=True).rsplit(",", 1)[-1].strip()
              for a in soup.select("div.text-dark-grey > span.normal-text")}
    return make_job(soup.find("h1").get_text(strip=True),
                    company.get_text(strip=True) if company else "",
                    ", ".join(sorted(c for c in cities if c)),
                    "\n\n".join(sections), url, expired=expired)


def _location(loc) -> str:
    locs = loc if isinstance(loc, list) else [loc or {}]
    names = {l.get("address", {}).get("addressRegion") or l.get("address", {}).get("addressLocality") for l in locs}
    return ", ".join(sorted(n for n in names if n))


def _salary(s) -> str | None:
    if not isinstance(s, dict) or not isinstance(s.get("value"), dict):
        return None
    v = s["value"]
    lo, hi = v.get("minValue"), v.get("maxValue")
    if not lo and not hi:
        return None
    return f"{lo or '?'} - {hi or '?'} {s.get('currency', '')}/{v.get('unitText', '')}".strip()


# ---------- 3. Fallback: data/manual ----------
def load_manual() -> list[dict]:
    """File .md/.txt với front-matter:
    ---
    title: ...
    company: ...
    location: ...
    url: ...
    ---
    nội dung JD
    """
    jobs = []
    for f in sorted([*MANUAL_DIR.glob("*.md"), *MANUAL_DIR.glob("*.txt")]):
        text = f.read_text(encoding="utf-8")
        meta, body = {}, text
        m = re.match(r"^---\n(.*?)\n---\n(.*)$", text, re.S)
        if m:
            meta = dict(line.split(":", 1) for line in m.group(1).splitlines() if ":" in line)
            meta = {k.strip(): v.strip() for k, v in meta.items()}
            body = m.group(2)
        jobs.append(make_job(meta.get("title", f.stem), meta.get("company", "Unknown"),
                             meta.get("location", ""), body, meta.get("url", f"file://{f.name}"),
                             meta.get("salary")))
    return jobs


# ---------- pipeline ----------
def read_sources() -> list[str]:
    lines = SOURCES.read_text(encoding="utf-8").splitlines()
    return [l.strip() for l in lines if l.strip() and not l.startswith("#")]


def scrape(url: str) -> dict:
    return momo_detail(url) if "momo.careers/jobs/" in url else jsonld_job(url)


def main():
    old = {j["source_url"]: j for j in json.loads(OUT.read_text())} if OUT.exists() else {}

    # Bước 1: mở rộng trang danh sách -> URL chi tiết
    urls = []
    for src in read_sources():
        if "momo.careers/momo-talent" in src:
            try:
                found = momo_list(src)
                print(f"[list] {src} -> {len(found)} job AI/ML")
                urls += found
            except Exception as e:
                print(f"[list] LỖI {src}: {e} -> dùng các URL MoMo đã có trong cache")
                urls += [u for u in old if "momo.careers/jobs/" in u]
        else:
            urls.append(src)
    urls = list(dict.fromkeys(urls))  # bỏ trùng, giữ thứ tự

    # Bước 2: scrape từng job, lỗi -> dùng bản cũ
    jobs = {}
    for url in urls:
        try:
            job = scrape(url)
            tag = "[expired]" if job["expired"] else "[ok]     "
            print(f"{tag} {job['title']} | {job['company']} | {len(job['description'])} chars")
        except Exception as e:
            job = old.get(url)
            print(f"[fail] {url}: {e} -> {'dùng cache' if job else 'bỏ qua'}")
        if job:
            jobs[job["job_id"]] = job

    # Bước 3: fallback thủ công
    for job in load_manual():
        print(f"[manual] {job['title']} | {job['company']}")
        jobs[job["job_id"]] = job

    OUT.write_text(json.dumps(list(jobs.values()), ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=> {len(jobs)} JD -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
