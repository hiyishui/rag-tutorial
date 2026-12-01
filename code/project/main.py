"""劳动法问答助手的命令行入口。在 code/project/ 目录下运行：uv run python main.py <命令>

  fetch        下载 18 份文件的 19 个官方页面（第 10 份没有来源），缓存到 data/project/raw/（第八章第一节）
  survey       概览语料：每份文件的正文容器、条数、条号写法、章节层级和字数（第八章第一节）
  closed-book  不检索，直接把 5 个典型请求交给模型（第八章第一节）
"""

import argparse
import json
import re
import time

import config
from modules import data_preparation as dp

CN = dp.CN


def fetch():
    start = time.perf_counter()
    results = dp.fetch_all()
    for source, k, path, status in results:
        print(f"{source['id']:>2} {dp.pad(source['short'], 24)}{dp.pad(source['pages'][k]['role'], 16)}{path.name}  {status}")
    missing = [s for s in dp.load_sources() if not s["pages"]]
    print(f"共 {len(results)} 个页面，用时 {time.perf_counter() - start:.1f} 秒；没有来源的："
          + "、".join(f"{s['id']} {s['short']}（{s['note']}）" for s in missing))


def survey():
    sources = [s for s in dp.load_sources() if s["pages"]]
    if missing := [s["short"] for s in sources if not dp.raw_path(s, 0).exists()]:
        print(f"这些文件的页面还没有下载，请先运行 uv run python main.py fetch：{'、'.join(missing)}")
        return
    rows = {s["id"]: dp.survey(s) for s in sources}
    print("== 1. 每份文件的主页面 ==")
    print(f"{'#':>2} {dp.pad('简称', 24)}{dp.pad('正文容器', 16)}{'条数':>4}  {dp.pad('编号连续', 9)}{dp.pad('条号写法', 10)}"
          f"{dp.pad('层级', 6)}{'字数':>6}  页面里还有")
    for s in sources:
        r = rows[s["id"]]
        styles = "、".join(r["styles"])
        print(f"{s['id']:>2} {dp.pad(s['short'], 24)}{dp.pad(r['selector'], 16)}{len(r['articles']):>4}  "
              f"{dp.pad('是' if r['continuous'] else '否', 9)}{dp.pad(styles, 10)}{dp.pad('、'.join(r['levels']) or '-', 6)}"
              f"{r['chars']:>6}  {'、'.join(r['extras']) or '-'}")

    articles = [(s, n, text) for s in sources for n, text in rows[s["id"]]["articles"]]
    median, p90, longest = dp.length_stats([len(text) for _, _, text in articles])
    print(f"\n== 2. 规模 ==\n{len(sources)} 份文件，{len(articles)} 条，条文共 {sum(len(t) for _, _, t in articles)} 字；"
          f"每条中位数 {median:.0f} 字，90% 不超过 {p90:.0f} 字，最长 {longest} 字")
    print("最长的 5 条：" + "；".join(f"{s['short']}第{n}条 {len(t)} 字" for s, n, t in sorted(articles, key=lambda a: -len(a[2]))[:5]))

    cited = [(s, text) for s, _, text in articles if re.search(rf"第[{CN}]+条", text)]
    other = [(s, text) for s, text in cited if re.search(rf"(《[^》]+》|[^本]法)第[{CN}]+条", text)]
    print(f"\n== 3. 条文之间的引用 ==\n{len(cited)} 条引用了别的条文，其中 {len(other)} 条引用了其他法规，例如：")
    for s, text in other[:2]:
        print(f"  [{s['short']}] {text[:60]}……")

    print("\n== 4. 劳动合同法的 2012 年修改决定（第二个页面）==")
    contract = next(s for s in sources if s["short"] == "劳动合同法")
    _, lines = dp.page_lines(dp.raw_path(contract, 1))
    print("\n".join(f"  {line[:50]}……" for line in lines if re.match(r"^[一二三四]、将第", line)))


def closed_book():
    from modules import llm  # 只有这个命令要连模型服务

    for x in json.loads(config.TYPICAL.read_text(encoding="utf-8")):
        start = time.perf_counter()
        answer = llm.chat([{"role": "user", "content": x["question"]}])
        print(f"== 请求 {x['id']}：{x['question']}（{time.perf_counter() - start:.1f} 秒）==\n{answer}\n")


if __name__ == "__main__":
    commands = {"fetch": fetch, "survey": survey, "closed-book": closed_book}
    parser = argparse.ArgumentParser(description="劳动法问答助手")
    parser.add_argument("command", choices=commands)
    commands[parser.parse_args().command]()
