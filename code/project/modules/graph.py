"""引用与废止关系图（第九章第四节）：条文是节点，条文之间写明的关系是边，全部由程序从数据里取出，不用模型抽取。

  引用：A 的原文写着“依照本法第四十一条”“《中华人民共和国劳动法》第四十四条”，连 A → B（正则同第三节的 agent.references）；
  废止：B 废止了 A 的某一款（laws.jsonl 的 repealed 字段），连 B → A；
  修改：A 按修改决定改过（note 字段），连 决定 → A；决定不在语料里，单独作为一个文件节点。
用 networkx 的 MultiDiGraph 存：边有方向，两个节点之间可以有不止一种关系，边的 key 是关系的名字。
"""

import re
from collections import Counter

import networkx as nx

from modules import agent as ag
from modules import generation as gen
from modules import retrieval as rt

AMENDMENT = re.compile(r"按 (\d{4}) 年修改决定修改")  # note 字段的写法，如“按 2012 年修改决定修改”


def build(records):
    """建图，返回 MultiDiGraph。节点属性 kind 是“条文”或“文件”。"""
    graph = nx.MultiDiGraph()
    for i in records:
        graph.add_node(i, kind="条文")
    for i, r in records.items():
        for j in ag.references(r, records):
            graph.add_edge(i, j, key="引用")
        for j in ag.replacements(r, records):
            graph.add_edge(j, i, key="废止")
        if m := AMENDMENT.search(r.get("note") or ""):
            document = f"关于修改《{r['law']}》的决定（{m.group(1)} 年）"
            graph.add_node(document, kind="文件")
            graph.add_edge(document, i, key="修改")
    return graph


def linked(graph, node, key, incoming):
    """node 的某一种关系：incoming=False 是 node 指向的节点（它引用的），True 是指向 node 的节点（引用它的）。"""
    edges = graph.in_edges(node, keys=True) if incoming else graph.out_edges(node, keys=True)
    return [a if incoming else b for a, b, k in edges if k == key]


def neighbors(graph, ids, reverse=True):
    """ids 在图上走一步能到的条文，按 ids 的先后排列，不含 ids 本身。每一条依次取：它引用的、废止它的（同第三节的补全），
    reverse=True 时再加上引用它的。"""
    found = []
    for i in ids:
        nexts = linked(graph, i, "引用", False) + linked(graph, i, "废止", True)
        if reverse:
            nexts += linked(graph, i, "引用", True)
        found += [j for j in nexts if j not in ids and j not in found and graph.nodes[j]["kind"] == "条文"]
    return found


RELATIONS = [("引用了", "引用", False), ("被这些条文引用", "引用", True), ("废止了", "废止", False),
             ("被废止，依据", "废止", True), ("修改了", "修改", False), ("被修改，依据", "修改", True)]


def describe(graph, node):
    """一个节点的全部关系，一种一行；没有任何关系时返回空列表。"""
    return [f"{title}：{'、'.join(found)}" for title, key, incoming in RELATIONS
            if (found := linked(graph, node, key, incoming))]


def summary(graph):
    """图的概况：节点、各种边的条数，被引用最多的条文。"""
    kinds = Counter(kind for _, kind in graph.nodes(data="kind"))
    edges = Counter(k for _, _, k in graph.edges(keys=True))
    cited = Counter(b for _, b, k in graph.edges(keys=True) if k == "引用")
    lines = ["节点：" + "，".join(f"{k} {n} 个" for k, n in kinds.items()),
             "边：" + "，".join(f"{k} {n} 条" for k, n in edges.items()),
             f"有关系的条文：{sum(1 for i, kind in graph.nodes(data='kind') if kind == '条文' and graph.degree(i))} 条",
             "被引用最多的条文：" + "、".join(f"{i}（{n} 次）" for i, n in cited.most_common(5))]
    return lines


def find(text, records):
    """把“劳动合同法第四十一条”或“《中华人民共和国劳动合同法》第41条”这样的写法换成记录 id；认不出时返回 []。"""
    if text in records:
        return [text]
    laws, numbers = rt.parse(text)
    if len(laws) != 1:
        return []
    return [i for n in numbers if (i := f"{laws[0]}第{gen.chinese_number(n)}条") in records]
