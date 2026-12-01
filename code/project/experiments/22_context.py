"""第八章第三节实验：索引文字去掉出处，只留原文，点名法规的问题还能找对吗？

两类问题，都由程序从 laws.jsonl 生成，问题里的法规名去掉“中华人民共和国”，更像平时的说法：
  施行：每份文件问一次“什么时候开始施行”，标准答案是写着“自……起施行（执行、实施）”的最后一条；
  目的：第一条以“为”开头的文件，问一次“是为了什么制定的”，标准答案是第一条。
对照索引建在系统的临时文件夹里，运行结束或中途出错都会自动删除；要先运行过 main.py build-index。
807 条原文和 35 个问题都要调用嵌入模型算向量，约 20 秒。
运行（在 code/project/ 目录下）：uv run python experiments/22_context.py
"""

import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402
from modules import index_construction as ic  # noqa: E402


def questions(records):
    """返回 [(类别, 问题, 标准答案 id)]。"""
    result, effective = [], {}
    for r in records:
        if re.search(r"自.{0,20}起(施行|执行|实施)", r["text"]):
            effective[r["law"]] = r  # 同一份文件里有几条时，留下最后一条
    for law, r in effective.items():
        result.append(("施行", f"{law.removeprefix('中华人民共和国')}什么时候开始施行？", r["id"]))
    for r in records:
        if r["number"] == 1 and r["text"].startswith("第一条　为"):
            result.append(("目的", f"{r['law'].removeprefix('中华人民共和国')}是为了什么制定的？", r["id"]))
    return result


def top1(client, field, data):
    return [h[0]["id"] for h in client.search(ic.COLLECTION, data=data, anns_field=field, limit=1, output_fields=["id"])]


if __name__ == "__main__":
    records = ic.load_records()
    qs = questions(records)
    print(f"共 {len(qs)} 个问题，例如：" + "；".join(f"{q}（{gold}）" for _, q, gold in qs[:2]))

    main = ic.open_client()
    folder = tempfile.TemporaryDirectory()
    plain = ic.open_client(Path(folder.name) / "plain.db")
    ic.create_collection(plain)
    rows = [{**ic.to_row(r), "search_text": r["text"]} for r in records]  # 只换检索文字：去掉出处，只留原文
    for row, vector in zip(rows, ic.embed([row["search_text"] for row in rows])):
        row["dense"] = vector
    plain.insert(ic.COLLECTION, rows)

    query_vectors = ic.embed([q for _, q, _ in qs])
    results = {}
    for name, client in (("只有原文", plain), ("出处 + 原文", main)):
        results[name] = {"dense": top1(client, "dense", query_vectors), "sparse": top1(client, "sparse", [q for _, q, _ in qs])}
    plain.close()
    ic.release(Path(folder.name) / "plain.db")
    folder.cleanup()

    kinds = ("施行", "目的")
    print("\n第一名命中数：" + "".join(dp.pad(k, 8, True) for k in kinds) + dp.pad("合计", 8, True))
    for name, by_field in results.items():
        for field, label in (("dense", "向量"), ("sparse", "BM25")):
            hits = [found == gold for found, (_, _, gold) in zip(by_field[field], qs)]
            cells = [f"{sum(h for h, x in zip(hits, qs) if x[0] == k)}/{sum(1 for x in qs if x[0] == k)}" for k in kinds]
            print(dp.pad(f"{name} · {label}", 22) + "".join(dp.pad(c, 8, True) for c in cells + [f"{sum(hits)}/{len(qs)}"]))

    for name, field, label in (("只有原文", "dense", "向量检索"), ("出处 + 原文", "sparse", "BM25 检索")):
        wrong = [(q, gold, found) for (_, q, gold), found in zip(qs, results[name][field]) if found != gold]
        print(f"\n{name}时，{label}答错的 {len(wrong)} 题" + ("（只列前 5 题）" if len(wrong) > 5 else "") + "：")
        for q, gold, found in wrong[:5]:
            print(f"  {q}  应为 {gold}，第一名是 {found}")
