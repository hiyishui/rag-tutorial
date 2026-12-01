"""劳动法问答助手的命令行入口。在 code/project/ 目录下运行：uv run python main.py <命令>

  fetch        下载 19 份文件的 20 个官方页面，缓存到 data/project/raw/（第八章第一节；第 10 份的来源是第二节补上的）
  survey       概览语料：每份文件的正文容器、条数、条号写法、章节层级和字数（第八章第一节）
  closed-book  不检索，直接把 5 个典型请求交给模型（第八章第一节）
  build-data   把页面按条解析成记录，检查通过后写入 data/project/laws.jsonl（第八章第二节）
  build-index  把 laws.jsonl 写进 Milvus Lite，建向量和 BM25 两路索引；只更新变了的记录，--rebuild 全部重建（第八章第三节）
  search       检索一个问题，列出前 5 条；不给问题时检索 5 个典型请求，标出依据（第八章第四节）
  ask          回答一个问题：检索，再让模型依据检索到的条文作答，边生成边输出，最后核对引用（第八章第五节）
  evaluate     在评测集的 50 题上跑一遍完整流程，按题型打印检索和生成的成绩（第八章第六节）
  chat         命令行多轮对话：追问会结合前文改写，/new 开始新对话，/exit 退出（第八章第七节）
  web          Gradio 网页界面，多轮对话，默认在 http://127.0.0.1:7860（第八章第七节）
  agent        用 Agentic RAG 工作流回答一个问题：规划、计算、检索、顺着引用补全、判断资料够不够、生成，列出每一步（第九章第三节）
  graph        查引用与废止关系图：给一条条文，列出它引用了谁、被谁引用、废止和修改关系；不给时打印图的概况（第九章第四节）
  service      以服务的方式回答一个问题：输入检查、答案缓存、输出检查，每一步的用时记进 data/project/cache/traces.jsonl（第九章第五节）
"""

import argparse
import json
import re
import sys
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
          + ("、".join(f"{s['id']} {s['short']}（{s['note']}）" for s in missing) or "无"))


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


def chars(record):
    """一条记录的字数：含条号，不算换行。"""
    return len(record["text"].replace("\n", ""))


def build_data():
    from modules import law_parser as lp

    sources = [s for s in dp.load_sources() if s["pages"]]
    if missing := [s["short"] for s in sources for k in range(len(s["pages"])) if not dp.raw_path(s, k).exists()]:
        print(f"这些文件的页面还没有下载，请先运行 uv run python main.py fetch：{'、'.join(dict.fromkeys(missing))}")
        return
    start = time.perf_counter()
    records = lp.build()
    print("== 1. 每份文件解析出的记录 ==")
    print(f"{'#':>2} {dp.pad('简称', 24)}{dp.pad('条文', 6, True)}{dp.pad('附录附件', 10, True)}{dp.pad('整篇', 6, True)}  "
          f"{dp.pad('章节', 10)}{dp.pad('字数', 6, True)}")
    for short in dict.fromkeys(r["short"] for r in records):
        own = [r for r in records if r["short"] == short]
        chapters, sections = {r["chapter"] for r in own} - {None}, {(r["chapter"], r["section"]) for r in own if r["section"]}
        levels = (f"{len(chapters)} 章" if chapters else "") + (f" {len(sections)} 节" if sections else "")
        counts = [sum(1 for r in own if r["number"]), sum(1 for r in own if r["label"].startswith("附")),
                  sum(1 for r in own if not r["label"])]
        cells = "".join(dp.pad(str(n or "-"), w, True) for n, w in zip(counts, [6, 10, 6]))
        print(f"{own[0]['doc_id']:>2} {dp.pad(short, 24)}{cells}  {dp.pad(levels or '-', 10)}{sum(chars(r) for r in own):>6}")
    median, p90, longest = dp.length_stats([chars(r) for r in records])
    top = max(records, key=chars)
    print(f"共 {len(records)} 条记录，{sum(chars(r) for r in records)} 字；每条中位数 {median:.0f} 字，"
          f"90% 不超过 {p90:.0f} 字，最长的是{top['id']}，{longest} 字")

    print("\n== 2. 修改与废止 ==")
    for r in records:
        if "note" in r:
            print(f"  {r['id']}：{r['note']}，文字取自 {r['source']}")
        for x in r.get("repealed", []):
            print(f"  {r['id']}：第 {x['paragraph']} 款自 {x['date']} 起废止，依据{x['by']}")

    print("\n== 3. 检查 ==")
    found = lp.check(records)
    for name, problems in found.items():
        print(f"  {name}：{'通过' if not problems else '；'.join(problems[:5])}")
    if any(found.values()):
        print("有检查没通过，没有写入", config.LAWS.name)
        return

    sample = next(r for r in records if "repealed" in r)
    print(f"\n== 4. 一条记录的样子：{sample['id']} ==\n{json.dumps(sample, ensure_ascii=False, indent=2)}")
    lp.write(records)
    print(f"\n已写入 {config.LAWS.relative_to(config.ROOT)}：{len(records)} 行，{config.LAWS.stat().st_size / 1024:.0f} KB；"
          f"用时 {time.perf_counter() - start:.1f} 秒")


def build_index(rebuild):
    from modules import index_construction as ic

    records = ic.load_records()
    client = ic.open_client()
    print(f"== 1. 同步索引（{'全部重建' if rebuild else '只更新变了的记录'}）==")
    stats = ic.sync(client, records, rebuild)
    for key, name in (("added", "新增"), ("updated", "修改"), ("removed", "删除")):
        ids = stats[key]
        print(f"  {name} {len(ids)} 条" + (f"：{'、'.join(ids[:3])}{' 等' if len(ids) > 3 else ''}" if ids else ""))
    print(f"  算向量 {len(stats['added']) + len(stats['updated'])} 条，用时 {stats['embed_s']:.1f} 秒；"
          f"写入用时 {stats['write_s']:.1f} 秒")

    print("\n== 2. 检查 ==")
    ids = ic.indexed(client)
    same = set(ids) == {r["id"] for r in records}
    print(f"  索引里 {len(ids)} 条，laws.jsonl 里 {len(records)} 条，id 完全一致：{'是' if same else '否'}")
    longest = max(records, key=lambda r: len(ic.search_text(r)))
    tokens = ic.count_tokens(ic.search_text(longest))
    print(f"  最长的检索文字是{longest['id']}，{len(ic.search_text(longest))} 字、{tokens} 个 token"
          f"（本机 Ollama 的 bge-m3 一次最多处理 2048 个，超出部分会被截掉）")
    start = time.perf_counter()
    failed = ic.self_check(client, records)
    for field, name in (("dense", "向量这一路"), ("sparse", "BM25 这一路")):
        print(f"  用自己去查，{name}第一名是自己：{len(records) - len(failed[field])}/{len(records)}"
              + "".join(f"；{a} → {b}" for a, b in failed[field][:5]))
    print(f"  检查用时 {time.perf_counter() - start:.1f} 秒")

    row = ic.to_row(next(r for r in records if r["id"] == "社会保险法第四十三条"))
    print(f"\n== 3. 一条记录写进索引的样子：{row['id']}（另有 dense、sparse 两个向量字段）==")
    print(json.dumps({**row, "fingerprint": row["fingerprint"][:16] + "…"}, ensure_ascii=False, indent=2))


def search(question):
    from modules import retrieval as rt

    if not (retriever := open_retriever()):
        return
    if question:
        items = [(question, [], [])]
    else:  # 不给问题时检索 5 个典型请求：依据标“← 依据”，要避开的已废止条款标“← 要避开”
        items = [(x["question"], [rt.ref_id(r) for r in x["basis"]], [rt.ref_id(r) for r in x.get("avoid", [])])
                 for x in json.loads(config.TYPICAL.read_text(encoding="utf-8"))]
    found = 0
    for q, basis, avoid in items:
        start = time.perf_counter()
        result = retriever.retrieve(q)
        found += sum(i in basis for i, _ in result["hits"])
        laws = f"，点名：{'、'.join(result['laws'])}" if result["laws"] else ""
        print(f"\n== {q}（{result['route']}{laws}；{time.perf_counter() - start:.1f} 秒）==")
        if result.get("query", q) != q:
            print(f"  按“{result['query']}”检索")
        if not result["hits"]:
            print("  没有找到")
        for i, score in result["hits"]:
            mark = "  ← 依据" if i in basis else "  ← 要避开" if i in avoid else ""
            record = retriever.records[i]
            first = record["text"].split("\n")[0].removeprefix(record["label"]).lstrip("　")  # 第一行去掉条号
            print(f"  {'' if score is None else f'{score:.3f}  '}{i}：{first[:24]}…{mark}")
    if not question:
        print(f"\n{len(items)} 个典型请求的 {sum(len(b) for _, b, _ in items)} 条依据，进了前 5 条的有 {found} 条")


def ask(question):
    if not question:
        print('请给出问题，如：uv run python main.py ask "试用期公司可以随便辞退我吗？"')
        return
    from modules import generation as gen

    if not (retriever := open_retriever()):
        return
    start = time.perf_counter()
    retrieval = retriever.retrieve(question)
    print(f"== {question}（{retrieval['route']}，检索用时 {time.perf_counter() - start:.1f} 秒）==")
    if retrieval.get("query", question) != question:
        print(f"按“{retrieval['query']}”检索")
    if reply := gen.direct_reply(question, retrieval, retriever.records):
        print(reply)
        return
    context, used = gen.build_context([retriever.records[i] for i, _ in retrieval["hits"]])
    start, pieces = time.perf_counter(), []
    for piece in gen.generate(question, context, stream=True):  # 边生成边输出
        print(piece, end="", flush=True)
        pieces.append(piece)
    answer = "".join(pieces)
    cited, invalid, refused = gen.check(answer, used)
    print(f"\n\n（生成用时 {time.perf_counter() - start:.1f} 秒；资料 {len(used)} 条，"
          + ("拒答）" if refused else f"引用了其中 {len(cited)} 条）"))
    for n in cited:
        print(f"  [{n}] " + (f"超出资料范围（资料共 {len(used)} 条）" if n in invalid else gen.cite_name(used[n - 1])))
    if note := gen.lookup_note(retrieval, used, refused):
        print(note)


def evaluate():
    from modules import evaluation as ev

    items = ev.load_eval_set()
    if not (retriever := open_retriever()):
        return
    problems = ev.check_eval_set(items, retriever.records)
    print(f"评测集 {len(items)} 题，标注检查" + ("通过" if not problems else "发现问题：\n  " + "\n  ".join(problems)))
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，不计入用时
    rows = [ev.answer_item(retriever, x) for x in items]
    config.CACHE.mkdir(parents=True, exist_ok=True)
    (config.CACHE / "evaluate.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"每题平均 {sum(r['seconds'] for r in rows) / len(rows):.1f} 秒（含检索和生成）；回答存在 data/project/cache/evaluate.json\n")
    ev.report(items, rows, retriever.records)


def open_retriever():
    """打开检索器；索引和 laws.jsonl 对不上时提示先建索引，返回 None。
    config.QUERY_MODE 不是 "none" 时，外面再包一层查询理解，检索之前先变换问题（第九章第一节）。"""
    from modules import query as qu
    from modules import retrieval as rt

    retriever = rt.Retriever()
    if stale := retriever.stale():
        print(f"索引和 laws.jsonl 有 {len(stale)} 条对不上（如 {stale[0]}），请先运行 uv run python main.py build-index")
        return None
    return retriever if config.QUERY_MODE == "none" else qu.QueryRetriever(retriever, config.QUERY_MODE)


def agent(question):
    if not question:
        print('请给出问题，如：uv run python main.py agent "我是男职工，1970 年 5 月出生，哪年哪月退休？"')
        return
    from modules import agent as ag
    from modules import generation as gen

    if not (retriever := open_retriever()):
        return
    row = ag.Workflow(retriever).run(question)
    print(f"== {question}（用时 {row['seconds']:.1f} 秒，调用模型 {row['calls']} 次）==")
    for step in row["steps"]:
        print(f"  {step}")
    print(gen.render(row["answer"], [retriever.records[i] for i in row["used"]]))


def graph(target):
    from modules import graph as gr
    from modules import index_construction as ic

    records = {r["id"]: r for r in ic.load_records()}
    links = gr.build(records)
    if not target:
        print("\n".join(gr.summary(links)))
        return
    if not (ids := gr.find(target, records)):
        print(f"认不出“{target}”，请写法规名和条号，如：uv run python main.py graph 劳动合同法第四十一条")
        return
    for i in ids:
        print(f"== {i} ==")
        print("\n".join(gr.describe(links, i)) or "图上没有和它相连的条文")


def service(question):
    if not question:
        print('请给出问题，如：uv run python main.py service "试用期公司可以随便辞退我吗？"')
        return
    from modules import production as pr

    if not (retriever := open_retriever()):
        return
    record = pr.Service(retriever, cache=pr.AnswerCache(), trace_path=config.TRACES).answer(question)
    print(record["answer"])
    steps = "，".join(f"{s['name']} {s['ms']:.0f}" for s in record["spans"])
    print(f"\n（{record['outcome']}；共 {record['total_ms']:.0f} 毫秒：{steps}）\n追踪记录 {record['trace_id']} 已写入 {config.TRACES}")


def chat():
    from modules import conversation as cv

    if not (retriever := open_retriever()):
        return
    conv = cv.Conversation(retriever)
    print("劳动法问答助手：输入问题后回车；/new 开始新对话，/exit 退出")
    while True:
        try:
            question = input("\n你：").strip()
        except EOFError:  # 用管道输入时，读完就结束
            print()
            break
        if not sys.stdin.isatty():
            print(question)  # 用管道输入时，把输入也打印出来，输出才看得懂
        if question == "/exit":
            break
        if question == "/new":
            conv.reset()
            print("（已开始新对话）")
            continue
        if not question:
            continue
        print("助手：", end="", flush=True)
        for kind, payload in conv.stream(question):
            if kind == "rewrite":
                print(f"（按“{payload}”检索）", end="", flush=True)
            elif kind == "text":
                print(payload, end="", flush=True)
            else:
                print()
                if payload.cited:
                    print("依据：" + "；".join(cv.cite_lines(payload)))
                if payload.note:
                    print(payload.note)


def web():
    import gradio as gr

    from modules import conversation as cv

    if not (retriever := open_retriever()):
        return
    retriever.rerank("预热", ["劳动法第一条"])  # 先把重排模型加载好，第一个问题不用多等

    def respond(message, history, conv):
        """边生成边显示；生成完核对引用，把回答换成编号已换成法规名的版本，再列出依据。"""
        conv = conv or cv.Conversation(retriever)
        history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": ""}]
        prefix = ""  # 追问改写过时，先说明按什么问题检索，用户能看出有没有理解错
        for kind, payload in conv.stream(message):
            if kind == "rewrite":
                prefix = history[-1]["content"] = f"（按“{payload}”检索）\n\n"
            elif kind == "text":
                history[-1]["content"] += payload
            else:
                basis = "\n".join(f"- {line}" for line in cv.cite_lines(payload))
                history[-1]["content"] = prefix + payload.shown() + (f"\n\n**依据**\n{basis}" if basis else "")
            yield "", history, conv

    with gr.Blocks(title="劳动法问答助手") as demo:
        gr.Markdown("## 劳动法问答助手\n只依据 19 份劳动法规的原文回答，每句话标出依据；资料里没有的，会说没有找到依据。"
                    "仅供学习，不构成法律意见。")
        chatbot = gr.Chatbot(height=520, show_label=False)
        # 每个浏览器会话一个 Conversation，历史互不相通。初始值是 None，第一次提问时再建：
        # Gradio 会给每个新会话深拷贝一份初始值，而检索器拷贝不了（练习 1）
        state = gr.State(None)
        box = gr.Textbox(placeholder="输入问题，回车发送", show_label=False)
        new = gr.Button("开始新对话")
        box.submit(respond, [box, chatbot, state], [box, chatbot, state])
        new.click(lambda: ([], None), None, [chatbot, state])
    demo.queue(default_concurrency_limit=1)  # 一次只回答一个问题，其余的排队；这是 Gradio 的默认值，写出来是为了醒目
    demo.launch(server_name=config.WEB_HOST, server_port=config.WEB_PORT)


def closed_book():
    from modules import llm  # 只有这个命令要连模型服务

    for x in json.loads(config.TYPICAL.read_text(encoding="utf-8")):
        start = time.perf_counter()
        answer = llm.chat([{"role": "user", "content": x["question"]}])
        print(f"== 请求 {x['id']}：{x['question']}（{time.perf_counter() - start:.1f} 秒）==\n{answer}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="劳动法问答助手")
    parser.add_argument("command", choices=["fetch", "survey", "closed-book", "build-data", "build-index", "search", "ask",
                                            "evaluate", "chat", "web", "agent", "graph", "service"])
    parser.add_argument("question", nargs="?", help="search、ask、agent、service 的问题，graph 的条文；search 不给问题时检索 5 个典型请求")
    parser.add_argument("--rebuild", action="store_true", help="build-index 时删掉旧索引，全部重建")
    args = parser.parse_args()
    commands = {"fetch": fetch, "survey": survey, "closed-book": closed_book, "build-data": build_data,
                "build-index": lambda: build_index(args.rebuild), "search": lambda: search(args.question),
                "ask": lambda: ask(args.question), "evaluate": evaluate, "chat": chat, "web": web,
                "agent": lambda: agent(args.question), "graph": lambda: graph(args.question),
                "service": lambda: service(args.question)}
    commands[args.command]()
