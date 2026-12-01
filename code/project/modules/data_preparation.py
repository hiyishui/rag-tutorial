"""数据准备模块：获取官方页面、定位正文、概览语料（第八章第一节）。按条解析、清洗和元数据见 law_parser.py（第八章第二节）。

页面只下载一次，缓存在 data/project/raw/；遵守各站点的 robots.txt，两次请求之间至少间隔 1 秒。
"""

import json
import re
import statistics
import time
import unicodedata
import urllib.error
import urllib.request
import urllib.robotparser
from collections import Counter
from urllib.parse import urlsplit

from bs4 import BeautifulSoup
from pypdf import PdfReader

import config

_robots = {}
_last_request = 0.0
DISALLOW_ALL = ["User-agent: *", "Disallow: /"]
# 各站点页面模板的正文容器，按顺序找，用第一个找到的（第二章第一节：按 id 或 class 选正文容器）
CONTAINERS = ["#Zoom", "#UCAP-CONTENT", ".pages_content", ".txt_txt"]
BLOCKS = ["p", "div", "tr", "li", "table", "h1", "h2", "h3", "h4"]
CN = "零一二三四五六七八九十百"
ARTICLE = re.compile(rf"^第([{CN}]+)条(\s*)(.*)$")  # 三种写法：“第X条 正文”“第X条”单独一行“第X条正文”
HEADING = re.compile(rf"^第[{CN}]+\s*([编章节])")
STOP = re.compile(r"^(附件|附录|来源：|责任编辑|相关链接)")  # 条文到这里结束，后面是附件、附录或页脚
PAGE_NUMBER = re.compile(r"^\s*-\s*\d+\s*-\s*$")  # PDF 每页底部的“- 1 -”
EXTRAS = {"公布令": r"^中华人民共和国(国务院令|主席令)",  # 只认单独一行的令头，题注里的“国务院令第146号发布”不算
          "修改决定": r"作如下修改", "新闻电头或新闻稿": r"新华社|新闻发布会",
          "附件或附录": r"^(附件|附录)", "页脚": r"^(来源：|责任编辑|相关链接)"}


def load_sources():
    return json.loads(config.SOURCES.read_text(encoding="utf-8"))


def raw_path(source, k):
    """第 k 个页面（从 0 数）的缓存文件，如 data/project/raw/02_1.html 是劳动合同法的 2012 年修改决定；PDF 存成 .pdf。"""
    return config.RAW / f"{source['id']:02d}_{k}.{source['pages'][k].get('format', 'html')}"


def _get(url):
    """发一次 GET 请求，返回原始字节。和上一次请求至少间隔 FETCH_INTERVAL 秒。"""
    global _last_request
    time.sleep(max(0.0, _last_request + config.FETCH_INTERVAL - time.monotonic()))
    try:
        request = urllib.request.Request(url, headers={"User-Agent": config.USER_AGENT})
        with urllib.request.urlopen(request, timeout=30) as resp:
            return resp.read()
    finally:
        _last_request = time.monotonic()


def robots(url):
    """取这个站点的 robots.txt 规则，每个站点只取一次。

    按 RFC 9309：返回 4xx 表示没有这个文件，不限制；5xx 或网络错误表示暂时取不到，当作全部禁止。
    401/403 沿用 Python 标准库 urllib.robotparser 的做法，也当作全部禁止。
    """
    parts = urlsplit(url)
    site = f"{parts.scheme}://{parts.netloc}"
    if site not in _robots:
        parser = urllib.robotparser.RobotFileParser()
        try:
            rules = _get(f"{site}/robots.txt").decode("utf-8-sig", "ignore").splitlines()  # utf-8-sig 去掉开头的 BOM
        except urllib.error.HTTPError as e:
            rules = [] if 400 <= e.code < 500 and e.code not in (401, 403) else DISALLOW_ALL
        except urllib.error.URLError:
            rules = DISALLOW_ALL
        parser.parse(rules)
        _robots[site] = parser
    return _robots[site]


def fetch_all():
    """下载 sources.json 里的全部页面，已缓存的跳过。返回 [(来源, 第几个页面, 缓存路径, 状态)]。"""
    config.RAW.mkdir(parents=True, exist_ok=True)
    results = []
    for source in load_sources():
        for k, page in enumerate(source["pages"]):
            path = raw_path(source, k)
            if path.exists():
                status = "已缓存"
            elif not robots(page["url"]).can_fetch(config.USER_AGENT, page["url"]):
                status = "robots.txt 不允许，跳过"
            else:
                path.write_bytes(_get(page["url"]))
                status = "已下载"
            results.append((source, k, path, status))
    return results


def page_lines(path):
    """从缓存的页面里找到正文容器，返回（用的是哪个容器，非空的各行文字）。全角空格换成普通空格。

    只在块级标签和 <br> 处换行：有的页面一段一个 <p>，有的用 <br> 分行，条号还可能包在 <strong> 这类行内标签里，
    get_text("\\n") 会在每个标签处都断行，逐个取 <p> 又会把 <br> 分开的几条粘在一起。PDF 交给 pdf_lines()。
    """
    if path.suffix == ".pdf":
        return "PDF", pdf_lines(path)
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    for selector in CONTAINERS:
        container = soup.select_one(selector)
        if container is not None:
            for br in container.find_all("br"):
                br.replace_with("\n")
            for block in container.find_all(BLOCKS):
                block.insert_before("\n")
                block.append("\n")
            lines = (line.replace("\u3000", " ").strip() for line in container.get_text().splitlines())
            return selector, [re.sub(r"\s+", " ", line) for line in lines if line.strip()]
    raise ValueError(f"{path.name} 里找不到正文容器，可能是网站改版了")


def pdf_lines(path):
    """PDF 按版面提取文字，再把折行接回段落：pypdf 的 layout 模式保留了缩进，段落第一行前面有空格，折行没有。

    去掉页码行；法规正文里的半角空格没有含义（多是数字两侧的排版空格），一律删掉；半角括号换成全角。
    """
    paragraphs = []
    for page in PdfReader(path).pages:
        for line in page.extract_text(extraction_mode="layout").splitlines():
            if not line.strip() or PAGE_NUMBER.match(line):
                continue
            if line.startswith(" ") or not paragraphs:
                paragraphs.append(line)
            else:
                paragraphs[-1] += line
    return [p.replace(" ", "").replace("\u3000", " ").replace("(", "（").replace(")", "）").strip() for p in paragraphs]


def cn_number(text):
    """把“一百零二”这样的中文数字换成整数（条号最大到九百九十九）。

    逐字读：遇到数字先记下；遇到“十”“百”，把记下的数字乘上 10 或 100 加进总数（“十一”开头的“十”按 1 算）；
    最后把剩下的个位加上。如“一百零二”：一 → 百（100）→ 零 → 二，合计 102。
    """
    total, digit = 0, 0
    for ch in text:
        if ch == "十":
            total, digit = total + (digit or 1) * 10, 0
        elif ch == "百":
            total, digit = total + digit * 100, 0
        else:
            digit = CN.index(ch)
    return total + digit


def split_articles(lines):
    """简化的按条切分：从一个“第X条”开始，到下一个“第X条”、章节标题或附件、页脚为止。返回 [(条号, 正文)]。"""
    articles = []
    for line in lines:
        if STOP.match(line):
            break
        if m := ARTICLE.match(line):
            articles.append([cn_number(m.group(1)), m.group(3)])
        elif articles and not HEADING.match(line):
            articles[-1][1] += line
    return [(number, text) for number, text in articles]


def article_style(m):
    """条号的写法：空一格接正文、单独一行、紧接正文。"""
    return "单独一行" if not m.group(3) else "空一格" if m.group(2) else "紧接正文"


def survey(source):
    """概览一份文件的主页面：用的容器、页面里除条文外还有什么、条数、编号是否连续、条文写法、章节层级和字数。"""
    path = raw_path(source, 0)
    selector, lines = page_lines(path)
    articles = split_articles(lines)
    numbers = [n for n, _ in articles]
    extras = [name for name, pattern in EXTRAS.items() if any(re.search(pattern, line) for line in lines)]
    if path.suffix != ".pdf":  # PDF 没有网页标签，不数图片
        if images := len(BeautifulSoup(path.read_bytes(), "html.parser").select_one(selector).find_all("img")):
            extras.append(f"图片 {images} 张")
    return {"selector": selector, "articles": articles, "continuous": numbers == list(range(1, len(numbers) + 1)),
            "styles": Counter(article_style(m) for line in lines if (m := ARTICLE.match(line))),
            "levels": sorted({m.group(1) for line in lines if (m := HEADING.match(line))}, key="编章节".index),
            "extras": extras, "chars": sum(len(text) for _, text in articles)}


def length_stats(lengths):
    """条文长度的中位数、90 分位数和最大值。"""
    return statistics.median(lengths), statistics.quantiles(lengths, n=10)[-1], max(lengths)


def pad(text, width, right=False):
    """按显示宽度补空格：汉字和全角标点占两格。right=True 时空格补在左边，即右对齐。"""
    fill = " " * max(0, width - sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text))
    return fill + text if right else text + fill
