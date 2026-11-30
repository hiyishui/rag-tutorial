"""第四章第五节示例：父子块——用小块（条文的每一款、每一项）检索，返回它所在的整条。

一条条文按行拆成子块；检索在子块上进行，每条条文取它名下子块的最高分；重排和交给生成模型的都是整条。
运行（在项目根目录）：uv run python code/C4/13_parent_child.py
"""

from importlib import import_module

cc = import_module("13_contextual_chunks")
fusion, lexical, basics = cc.fusion, cc.lexical, cc.basics


def split_children(chunks):
    """每条条文按行拆开：返回（子块文字列表，每个子块所属条文的下标）。只有一行的条文，子块就是它自己。"""
    children, owners = [], []
    for i, chunk in enumerate(chunks):
        for line in chunk.page_content.splitlines():
            children.append(line)
            owners.append(i)
    return children, owners


if __name__ == "__main__":
    reranker = cc.cross.load_reranker()
    chunks, questions, golds = cc.load_eval()
    texts, names = [c.page_content for c in chunks], lexical.names_of(chunks)
    children, owners = split_children(chunks)
    print(f"== 1. 拆分：{len(chunks)} 条条文 → {len(children)} 个子块 ==")
    a44 = names.index("《中华人民共和国劳动法》第四十四条")
    question = questions[4]  # 第 5 题
    qv = basics.normalize(basics.embed([question]))[0]
    parent_score = float(basics.normalize(basics.embed([texts[a44]]))[0] @ qv)
    print(f"问题：{question}\n整条第四十四条的余弦相似度：{parent_score:.3f}")
    child_vectors = basics.normalize(basics.embed([c for c, o in zip(children, owners) if o == a44]))
    for child, score in zip([c for c, o in zip(children, owners) if o == a44], child_vectors @ qv):
        print(f"  子块 {score:.3f}  {child[:36]}…")

    print("\n== 2. 整条检索 vs 子块检索（每组三个数：第 1 名命中数 / 前 3 名命中数 / MRR）==")
    whole = cc.evaluate(reranker, questions, golds, cc.Index(texts, list(range(len(chunks))), len(chunks)), texts)
    child = cc.evaluate(reranker, questions, golds, cc.Index(children, owners, len(chunks)), texts)
    cc.report("整条检索", whole)
    cc.report("子块检索，返回整条", child)
    print("== 向量检索名次有变化的问题 ==")
    cc.changes(questions, whole, child, k=0)
    print("== 混合检索名次有变化的问题 ==")
    cc.changes(questions, whole, child, k=1)
