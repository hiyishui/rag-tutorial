"""第七章第二节示例：追查图·全局检索把标准条文丢在了哪一步。

全局检索一路要压缩三次：社区摘要（写摘要）→ 每个社区的部分回答（map）→ 合并成最终回答（reduce）。
对每条标准条文，看它在每一步还在不在（有没有被引用），找出第一次消失的那一步。
只读 19_compare.py 的缓存和社区摘要，不调用模型；请先运行 19_compare.py。
运行（在项目根目录）：uv run python code/C7/19_trace.py G3（换成 G1、G2、G4 看别的题）
"""

import json
import sys
from importlib import import_module

cmp = import_module("19_compare")
gs, short, pad = cmp.gs, cmp.bg.short, cmp.pad


def lost_at(article, summaries, partials, answer):
    """返回（所在社区序号或 None，这条标准条文第一次消失的那一步）。"""
    home = next((i for i, s in enumerate(summaries) if article in s["articles"]), None)
    if home is None:
        return None, "没有摘要：它的社区只有它 1 条"
    if article not in cmp.cited(summaries[home]["summary"]):
        return home, "写摘要：摘要里没提它"
    if home not in gs.relevant(partials):
        return home, "map：社区被判为无关"
    if article not in cmp.cited(partials[home]["points"]):
        return home, "map：部分回答没提它"
    if article not in cmp.cited(answer):
        return home, "reduce：合并时去掉了"
    return home, "一直保留到最终回答"


if __name__ == "__main__":
    qid = sys.argv[1] if len(sys.argv) > 1 else "G3"
    index = next(i for i, x in enumerate(cmp.QUESTIONS) if x["id"] == qid)
    x, record = cmp.QUESTIONS[index], cmp.load_results()["图·全局检索"][index]
    summaries = json.loads(gs.SUMMARIES.read_text(encoding="utf-8"))
    partials, used = record["partials"], gs.relevant(record["partials"])
    print(f"== {qid} {x['question']}（{len(summaries)} 个社区里 {len(used)} 个判为有关）==")
    print(f"{pad('方面', 30)}{pad('标准条文', 24)}{pad('社区', 6)}丢在哪一步")
    for a in x["aspects"]:
        for article in a["articles"]:
            home, step = lost_at(article, summaries, partials, record["answer"])
            print(f"{pad(a['aspect'], 30)}{pad(short(article), 24)}{pad('-' if home is None else f'#{home}', 6)}{step}")

    print("\n== 判为有关的社区写的部分回答 ==")
    for i in used:
        print(f"#{i}（{len(summaries[i]['articles'])} 条，含{short(summaries[i]['articles'][0])}等）{partials[i]['points']}")
    print(f"\n== 最终回答 ==\n{record['answer']}")
