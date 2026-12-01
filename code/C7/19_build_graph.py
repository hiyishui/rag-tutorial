"""第七章第二节示例：GraphRAG 的第一步——建图。用大模型从每条法条里抽取实体，把条文和实体连成一张图，再分出社区。

图里有两种节点：141 条条文、抽取出的实体（如“超龄劳动者”“工伤保险”）。两种边：条文提到实体（mentions）；
条文引用另一条条文（cites，用第七章第一节的正则找“《……》第X条”“本法第X条”）。
社区用 Louvain 算法在这张图上划分：连得紧的条文和实体分到同一组。
实体抽取要调用模型 141 次，本机约 2.5 分钟，结果存进 data/C7/entities.json；文件已存在时直接读取。
运行（在项目根目录）：uv run python code/C7/19_build_graph.py
"""

import json
from collections import Counter
from importlib import import_module

import networkx as nx

wf = import_module("18_workflow")  # 复用检索器、条文名，以及展开引用的 references
ar, gen, retriever, names = wf.ar, wf.gen, wf.retriever, wf.names
qt = gen.qt
ENTITIES = ar.ROOT / "data" / "C7" / "entities.json"
EXTRACT = ("从下面这条法条里抽取 2 到 6 个关键实体，用于把讨论同一件事的条文连起来：适用的人群或主体（如“超龄劳动者”“女职工”），"
           "以及涉及的事项（如“加班”“工伤保险”“年休假”“解除劳动合同”）。尽量用法条里的原词；"
           "不要抽取“劳动者”“用人单位”“国家”这类几乎每条都有的泛称，也不要抽取法规名和条号。\n\n{text}")
SCHEMA = {"type": "object", "properties": {"entities": {"type": "array", "items": {"type": "string"}}},
          "required": ["entities"], "additionalProperties": False}
MAX_SHARE = 0.15  # 出现在超过 15% 条文里的实体太泛，连上它等于把大半张图连在一起，建图时去掉
SEED = 42
SHORT = {"中华人民共和国劳动法": "劳动法", "超龄劳动者基本权益保障暂行规定": "超龄规定", "职工带薪年休假条例": "年休假条例"}


def short(name):
    """打印用的简称：“《中华人民共和国劳动法》第十条”→“劳动法第十条”。"""
    law, number = name[1:].split("》")
    return SHORT.get(law, law) + number


def extract(text):
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": EXTRACT.format(text=text)}], temperature=0, seed=SEED,
        response_format={"type": "json_schema", "json_schema": {"name": "entities", "schema": SCHEMA}}, **qt.EXTRA)
    return json.loads(resp.choices[0].message.content)["entities"]


def load_entities():
    """每条条文的实体：{条文名: [实体, ...]}。没有缓存时调用模型抽取。"""
    if ENTITIES.exists():
        return json.loads(ENTITIES.read_text(encoding="utf-8"))
    found = {names[i]: extract(retriever.texts[i]) for i in range(len(names))}
    ENTITIES.write_text(json.dumps(found, ensure_ascii=False, indent=1), encoding="utf-8")
    return found


def build_graph():
    """条文节点用“《法规名》第X条”命名，实体节点用实体本身命名；返回（图，被去掉的泛称实体）。"""
    found = load_entities()
    share = Counter(e for ents in found.values() for e in set(ents))
    too_common = {e for e, n in share.items() if n > MAX_SHARE * len(names)}
    graph = nx.Graph()
    for i, name in enumerate(names):
        graph.add_node(name, kind="article", index=i)
        for e in sorted(set(found[name]) - too_common):  # 排好序再加：集合的遍历顺序每次运行可能不同，会影响社区划分
            graph.add_node(e, kind="entity")
            graph.add_edge(name, e, kind="mentions")
        for j in wf.references(i):
            graph.add_edge(name, names[j], kind="cites")
    return graph, too_common


def communities(graph, resolution=1.0):
    """Louvain 社区划分，返回每个社区的条文下标列表（按社区大小从大到小；只含实体、没有条文的社区丢掉）。"""
    parts = nx.community.louvain_communities(graph, resolution=resolution, seed=SEED)
    groups = [sorted(graph.nodes[n]["index"] for n in part if graph.nodes[n]["kind"] == "article") for part in parts]
    return sorted([g for g in groups if g], key=len, reverse=True)


if __name__ == "__main__":
    graph, too_common = build_graph()
    kinds = Counter(d["kind"] for _, d in graph.nodes(data=True))
    edges = Counter(d["kind"] for _, _, d in graph.edges(data=True))
    print(f"== 1. 图的规模 ==\n条文 {kinds['article']} 个，实体 {kinds['entity']} 个；提到边 {edges['mentions']} 条，引用边 {edges['cites']} 条")
    print(f"太泛被去掉的实体（出现在超过 {MAX_SHARE:.0%} 的条文里）：{'、'.join(sorted(too_common)) or '无'}")
    degree = sorted(((graph.degree(n), n) for n, d in graph.nodes(data=True) if d["kind"] == "entity"), reverse=True)
    print("连接条文最多的实体：" + "、".join(f"{n}（{k}）" for k, n in degree[:12]))

    print("\n== 2. 从“超龄劳动者”出发，一步能到的条文 ==")
    print("、".join(short(n) for n in sorted(graph.neighbors("超龄劳动者"), key=lambda n: graph.nodes[n]["index"])))

    print("\n== 3. 社区 ==")
    groups = communities(graph)
    print(f"共 {len(groups)} 个社区，各含条文 {[len(g) for g in groups]} 条")
    for g in groups[:4]:
        tops = Counter(e for i in g for e in load_entities()[names[i]] if e in graph).most_common(4)
        print(f"{len(g)} 条：{'、'.join(short(names[i]) for i in g[:4])} 等；常见实体 {'、'.join(e for e, _ in tops)}")

    print("\n== 4. 抽查几条条文抽出的实体 ==")
    found = load_entities()
    for number in ["十", "二十四", "二十五", "二十七", "二十九"]:
        name = f"《中华人民共和国劳动法》第{number}条"
        print(f"{short(name)}：{'、'.join(found[name])}")
    print("连到“解除劳动合同”的条文：" + "、".join(short(n) for n in sorted(graph.neighbors("解除劳动合同"), key=lambda n: graph.nodes[n]["index"])))
    body = {n: t.split("\n", 1)[1] for n, t in zip(names, retriever.texts)}  # 去掉第一行的法规名、章名，只留条文正文
    absent = [f"{short(n)}“{e}”" for n, ents in found.items() for e in ents if e not in body[n]]
    print(f"没有原样出现在条文正文里的实体 {len(absent)} 个（共 {sum(map(len, found.values()))} 个）：{'、'.join(absent)}")
