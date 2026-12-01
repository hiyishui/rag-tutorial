"""数据准备模块（续）：把下载的页面解析成按条切分、带元数据的记录，写进 data/project/laws.jsonl（第八章第二节）。

一条记录是一个检索单位：一般是一条；附录、附件按“一、二、”各成一条；不分条的决定整篇算一条。
页面的获取和正文定位见 data_preparation.py。
"""

import json
import re
from collections import Counter

import config
from modules import data_preparation as dp

CN = dp.CN
ITEM = re.compile(rf"^（[{CN}]+）")  # 项：（一）（二）……，接在所属的款后面
PART = re.compile(rf"^([{CN}]+)、")  # 附录、附件里的“一、二、”
APPENDIX = re.compile(r"^(附录|附件)：?(.*)$")
FOOTER = re.compile(r"^(来源：|责任编辑|相关链接)")
AMEND = re.compile(rf"^[{CN}]+、将第([{CN}]+)条修改为：“(.*)$")
FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
CLAUSE_END = re.compile(r"[。：；]$")  # 一款或一项总是在句号、冒号或分号处结束


def normalize(line):
    """统一写法：全角数字换成半角；汉字后面的半角冒号换成全角（社会保险法第三十条的页面上有一处）。"""
    return re.sub(r"(?<=[\u4e00-\u9fff]):", "：", line.translate(FULLWIDTH_DIGITS))


def heading(line):
    """“第一章 总 则” → ("章", 1, "第一章 总则")；不是编、章、节标题时返回 None。"""
    m = re.match(rf"^第([{CN}]+)\s*([编章节])\s*(.*)$", line)
    return (m.group(2), dp.cn_number(m.group(1)), f"第{m.group(1)}{m.group(2)} {re.sub(r'\s', '', m.group(3))}") if m else None


def split_document(lines):
    """按条切分一份文件，返回（[{label, number, chapter, section, lines}]，附录或附件的各行）。

    第一条之前的标题、题注、公布令、修改决定和目录都不要。条号必须接着上一条往下编，否则这一行算上一条的正文：
    修改决定里、条文里以“第X条”开头的行，都不会被当成新的一条。
    """
    chapter = section = None
    articles = []
    for k, line in enumerate(lines):
        if articles and FOOTER.match(line):
            return articles, []
        if articles and APPENDIX.match(line):
            return articles, lines[k:]
        if h := heading(line):  # 目录里的章标题也会更新 chapter，但正文的“第一章”在第一条之前，又把它改了回来
            chapter, section = (chapter, h[2]) if h[0] == "节" else (h[2], None)
        elif (m := dp.ARTICLE.match(line)) and dp.cn_number(m.group(1)) == len(articles) + 1:
            articles.append({"label": f"第{m.group(1)}条", "number": len(articles) + 1, "chapter": chapter,
                             "section": section, "lines": [m.group(3)] if m.group(3) else []})
        elif articles:
            articles[-1]["lines"].append(line)
    return articles, []


def paragraphs(lines):
    """把一条的各行分成款：以“（一）”开头的行是项，接在上一款后面，其余每行是一款。"""
    result = []
    for line in lines:
        if ITEM.match(line) and result:
            result[-1] += "\n" + line
        else:
            result.append(line)
    return result


def appendix_parts(rest):
    """附录或附件：返回（“附录”或“附件”，标题，[(序号, 各行)]）。只有清单、没有正文的（如对照表图片）返回空列表。"""
    if not rest:
        return None, None, []
    kind, title = APPENDIX.match(rest[0]).groups()
    parts = []
    for line in rest[1:]:
        if FOOTER.match(line):
            break
        if m := PART.match(line):
            parts.append((m.group(1), [line]))
        elif parts:
            parts[-1][1].append(line)
        elif line != title:  # 标题有时单独占一行；最低工资规定的附件标题在“附件：”后和下一行各出现一次
            title += line
    return kind, title, parts


def amendments(lines):
    """修改决定里“将第X条修改为：“……””的新条文：{条号: [各行]}。引号里每段开头有一个“，最后一段结尾有一个”。"""
    result, current = {}, None
    for line in lines:
        if line.startswith("本决定自"):
            break
        if m := AMEND.match(line):
            current = result.setdefault(dp.cn_number(m.group(1)), [m.group(2)])
        elif current is not None:
            current.append(line.removeprefix("“"))
    return {number: new[:-1] + [new[-1].removesuffix("”")] for number, new in result.items()}


def record(source, label, body, url, number=None, chapter=None, section=None, head=None, **extra):
    """一条记录。text 是检索和展示用的文字：条文以条号开头，附录、附件先写标题，各款各占一行，已废止的款前面标“（已废止）”。"""
    repealed = {r["paragraph"] for r in extra.get("repealed", [])}
    lines = [f"（已废止）{p}" if i in repealed else p for i, p in enumerate(body, 1)]
    if number is not None:
        lines[0] = f"{label}　{lines[0]}"
    return {"id": source["short"] + label, "doc_id": source["id"], "law": source["name"], "short": source["short"],
            "level": source["level"], "label": label, "number": number, "chapter": chapter, "section": section,
            "text": "\n".join(([head] if head else []) + lines), "published": source["published"],
            "effective": source["effective"], "version": source["version"], "source": url, **extra}


def parse_source(source):
    """解析一份文件的全部页面，返回它的记录。"""
    pages = [[normalize(line) for line in dp.page_lines(dp.raw_path(source, k))[1]] for k in range(len(source["pages"]))]
    urls = [page["url"] for page in source["pages"]]
    lines, records = pages[0], []
    if attached := source.get("attached"):  # 页面里先是不分条的决定，整篇一条记录；后面附着按条写的办法
        cut, start = lines.index(attached["name"]), lines.index(source["name"]) + 1
        start += lines[start].startswith("（")  # 跳过题注
        records.append(record(source, "", lines[start:cut], urls[0]))
        source, lines = {**source, **attached}, lines[cut:]
    amend = {}  # 修改决定给出的新条文：{条号: (各行, 来源网址, 说明)}
    for k, page in enumerate(source["pages"][1:], 1):
        if "修改决定" in page["role"]:
            amend.update({n: (new, urls[k], f"按 {page['role']}修改") for n, new in amendments(pages[k]).items()})
    articles, rest = split_document(lines)
    for a in articles:
        new, url, note = amend.get(a["number"], (a["lines"], urls[0], None))
        extra = {"note": note} if note else {}
        if repealed := [{k: v for k, v in r.items() if k != "article"} for r in source.get("repealed", [])
                        if r["article"] == a["number"]]:
            extra["repealed"] = repealed
        records.append(record(source, a["label"], paragraphs(new), url, a["number"], a["chapter"], a["section"], **extra))
    kind, title, parts = appendix_parts(rest)
    for part, part_lines in parts:
        records.append(record(source, f"{kind}{part}", paragraphs(part_lines), urls[0], head=f"{kind}：{title}"))
    return records


def build():
    """解析 sources.json 里的全部文件，返回记录列表：按文件顺序，文件内按条号，附录、附件在最后。"""
    return [r for source in dp.load_sources() if source["pages"] for r in parse_source(source)]


def check(records):
    """逐项检查解析结果，返回 {检查项: [发现的问题]}，问题列表为空表示这一项通过。"""
    names = ["每份文件的条数和第八章第一节的概览一致", "续行没有以“第X条”开头（否则可能把下一条吞进来了）",
             "每一款、每一项都以“。”“：”“；”结尾（否则可能是一段话被拆开了）",
             "没有混进目录、章节标题、附件标记和页脚", "有章的文件，每条都标了所属的章", "id 不重复"]
    found = {name: [] for name in names}
    for source in dp.load_sources():
        if not source["pages"]:
            continue
        own = [r for r in records if r["doc_id"] == source["id"] and r["number"]]
        expected = len(dp.split_articles(dp.page_lines(dp.raw_path(source, 0))[1]))
        if len(own) != expected:
            found[names[0]].append(f"{source['short']}：解析出 {len(own)} 条，概览数出 {expected} 条")
        if any(r["chapter"] for r in own):
            found[names[4]] += [r["id"] for r in own if not r["chapter"]]
    for r in records:
        rest = r["text"].split("\n")[1:]  # 第一行是条号开头的第一款，或附录、附件的标题
        found[names[1]] += [f"{r['id']}：{line[:20]}" for line in rest if dp.ARTICLE.match(line)]
        if r["number"]:  # 附录、附件里有公式，决定只有一篇，只查条文
            found[names[2]] += [f"{r['id']}：{line[-20:]}" for line in r["text"].split("\n") if not CLAUSE_END.search(line)]
        found[names[3]] += [f"{r['id']}：{line[:20]}" for line in rest
                            if line == "目录" or heading(line) or APPENDIX.match(line) or FOOTER.match(line)]
    found[names[5]] = [i for i, n in Counter(r["id"] for r in records).items() if n > 1]
    return found


def write(records, path=config.LAWS):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
