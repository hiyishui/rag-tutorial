"""第二章第一节示例：解析 HTML 网页——同一个页面，四种取正文的方法，结果差多少。

数据：中国政府网刊登的《超龄劳动者基本权益保障暂行规定》（国务院公报 2026 年第 16 号）。
首次运行会下载页面并缓存到 data/C2/cache/（已加入 .gitignore），之后直接读缓存。

运行（在项目根目录）：uv run python code/C2/04_parse_html.py
"""

import re
import urllib.request
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="SOCKS support")  # trafilatura 导入时的无关提示
import trafilatura  # noqa: E402
from bs4 import BeautifulSoup  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # code/C2/xxx.py 向上两级是项目根目录
URL = "https://www.gov.cn/gongbao/2026/issue_12786/202606/content_7071610.html"
CACHE = ROOT / "data" / "C2" / "cache" / "overage_rules.html"
ARTICLE = re.compile(r"^第[一二三四五六七八九十百零]+条")
DATE = r"\d{4}年\d{1,2}月\d{1,2}日"


def fetch_html(url=URL, cache=CACHE):
    """只在缓存不存在时下载一次，避免反复请求网站。"""
    if not cache.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (rag-tutorial)"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(resp.read())
    return cache.read_text(encoding="utf-8")


def by_regex(html):
    text = re.sub(r"<[^>]+>", " ", html)  # 删掉所有标签
    return re.sub(r"\s+", " ", text).strip()


def by_soup(html):
    return BeautifulSoup(html, "html.parser").get_text(" ", strip=True)


def by_trafilatura(html):
    return trafilatura.extract(html) or ""


def article_paragraphs(html):
    """按 id 找到正文容器，逐个 <p> 取文本，空段落跳过。"""
    container = BeautifulSoup(html, "html.parser").select_one("#UCAP-CONTENT")
    if container is None:  # 选不到时 select_one 返回 None：多半是网站改版了，直接报错比悄悄返回空结果好
        raise ValueError("页面里找不到 #UCAP-CONTENT")
    paragraphs = [p.get_text().strip() for p in container.find_all("p")]
    return [p for p in paragraphs if p]


def note_dates(note):
    """题注里“公布”前面的最后一个日期是公布日期，“自……起施行”里的是施行日期。"""
    published = re.findall(DATE, note.split("公布")[0]) if "公布" in note else []
    effective = re.search(rf"自({DATE})起施行", note)
    return {"published": published[-1] if published else None,
            "effective": effective.group(1) if effective else None}


def page_metadata(html, paragraphs):
    """元数据来自两处：标题下方括号里的题注，以及页面的 <meta> 标签。"""
    soup = BeautifulSoup(html, "html.parser")
    meta = {m["name"]: m.get("content", "") for m in soup.find_all("meta") if m.get("name")}
    return {
        "title": paragraphs[0],
        "source": URL,
        **note_dates(paragraphs[1]),
        "issue": meta.get("lanmu"),
        "first_published_time": meta.get("firstpublishedtime"),
    }


def short(text, n=40):
    return text[:n].replace("\n", "⏎") + ("…" if len(text) > n else "")


if __name__ == "__main__":
    html = fetch_html()
    print("== 1. 读取页面 ==")
    print(f"HTML 共 {len(html.encode('utf-8'))} 字节，缓存：{CACHE.relative_to(ROOT)}")

    print("\n== 2. 四种取正文的方法 ==")
    results = {
        "A 正则删标签": by_regex(html),
        "B BeautifulSoup 整页取文本": by_soup(html),
        "C trafilatura 自动找正文": by_trafilatura(html),
        "D 按 id 选正文容器": "\n".join(article_paragraphs(html)),
    }
    for name, text in results.items():
        flags = f"含第一条：{'是' if '第一条' in text else '否'}，含第二十四条：{'是' if '第二十四条' in text else '否'}"
        print(f"[{name}] {len(text)} 字符；{flags}")
        print(f"    开头：{short(text, 30)}")
        print(f"    结尾：{'…' if len(text) > 30 else ''}{text[-30:]}".replace("\n", "⏎"))
    for name in ["A 正则删标签", "B BeautifulSoup 整页取文本"]:
        noise = re.search(r"function\s*\w*\s*\(", results[name])
        print(f"{name[0]} 里的脚本代码：{short(results[name][noise.start():], 30) if noise else '无'}")

    print("\n== 3. C 为什么失败：页面中途多了一个 </html> ==")
    lines = html.splitlines()
    ends = [no for no, line in enumerate(lines, 1) if "</html>" in line]
    print(f"</html> 出现在第 {ends} 行；第 {ends[0]} 行的下一行是：{lines[ends[0]].strip()}")
    soup = BeautifulSoup(html, "html.parser")
    print(f"解析后 <body> 里只剩 {len(soup.body.get_text(strip=True))} 个字符；"
          f"正文容器的父元素：{soup.select_one('div.content').parent.name}")
    fixed = by_trafilatura("\n".join(lines[:ends[0] - 1] + lines[ends[0]:]))  # 删掉提前出现的那个 </html>
    print(f"删掉第 {ends[0]} 行后再交给 trafilatura：{len(fixed)} 字符；含第一条：{'是' if '第一条' in fixed else '否'}，"
          f"含第二十四条：{'是' if '第二十四条' in fixed else '否'}")

    print("\n== 4. 换行加在哪里：get_text('\\n') 与逐段落 ==")
    container = soup.select_one("#UCAP-CONTENT")
    by_tag = container.get_text("\n", strip=True).splitlines()
    print(f"get_text('\\n', strip=True)：{len(by_tag)} 行，第 3–4 行：{by_tag[2:4]}")
    paragraphs = article_paragraphs(html)
    print(f"逐个 <p> 取文本：{len(paragraphs)} 段，第 3 段：{short(paragraphs[2], 30)}")

    print("\n== 5. 结构与元数据 ==")
    for key, value in page_metadata(html, paragraphs).items():
        print(f"{key}: {value}")
    articles = [p for p in paragraphs if ARTICLE.match(p)]
    print(f"条文：{len(articles)} 条，从「{ARTICLE.match(articles[0]).group()}」到「{ARTICLE.match(articles[-1]).group()}」；"
          f"另有 {len(paragraphs) - len(articles) - 2} 段接在前一条后面，是该条的后续各款")
