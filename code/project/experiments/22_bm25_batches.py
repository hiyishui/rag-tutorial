"""第八章第三节实验：Milvus Lite 3.2.2 里，建库后再写入的记录另算一套 BM25 统计量。

在索引的副本上（建在系统的临时文件夹里，结束时自动删除；不调用嵌入模型）：把劳动法第四十四条原样再写一次（upsert），再插入一条主键是“测试”、文字和放假办法第一条相同的记录，
看它们用自己的检索文字去查时的 BM25 分数和名次；再用第四章第一节的公式手算，统计量分别取全部 807 条、只取后写入的这两条。
最后用 sync() 同步一次（它会删掉“测试”，整体重写），看分数是否恢复。要先运行过 main.py build-index。
运行（在 code/project/ 目录下）：uv run python experiments/22_bm25_batches.py
"""

import math
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import jieba  # noqa: E402

import config  # noqa: E402
from modules import index_construction as ic  # noqa: E402

K1, B = 1.5, 0.75  # Milvus Lite 3.2.2 的默认值（第四章第一节）


def tokenize(text):
    """与 Milvus Lite 的 jieba 分词器相同：搜索模式，去掉空白，英文转小写（第四章第一节）。"""
    return [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip()]


def bm25(corpus, query, target):
    """target 这段文字对 query 的 BM25 分数，统计量（篇数、每个词出现在几篇里、平均长度）取自 corpus。"""
    docs = [Counter(tokenize(t)) for t in corpus]
    avgdl = sum(sum(d.values()) for d in docs) / len(docs)
    df = Counter(term for d in docs for term in d)
    d, dl, n = docs[target], sum(docs[target].values()), len(docs)
    return sum(c * math.log((n - df[t] + 0.5) / (df[t] + 0.5) + 1) * d[t] * (K1 + 1) / (d[t] + K1 * (1 - B + B * dl / avgdl))
               for t, c in Counter(tokenize(query)).items() if t in d)


def lookup(client, query, target):
    """用 query 做 BM25 检索，target 的分数和名次。"""
    hits = client.search(ic.COLLECTION, data=[query], anns_field="sparse", limit=1000,  # 比记录总数多，target 一定在里面
                         output_fields=["id"])[0]
    found = [h["id"] for h in hits]
    return f"分数 {hits[found.index(target)]['distance']:.1f}，第 {found.index(target) + 1} 名"


if __name__ == "__main__":
    records = ic.load_records()
    texts = {r["id"]: ic.search_text(r) for r in records}
    folder = tempfile.TemporaryDirectory()  # 运行结束或中途出错，都会自动删除
    shutil.copytree(config.INDEX_DB, Path(folder.name) / "laws.db")
    client = ic.open_client(Path(folder.name) / "laws.db")
    a, b = "劳动法第四十四条", "放假办法第一条"

    print("== 1. 写入前：用自己的检索文字去查 ==")
    print(f"  {a}：{lookup(client, texts[a], a)}；{b}：{lookup(client, texts[b], b)}")

    old = {r["id"]: r for r in client.query(ic.COLLECTION, filter=f'id in ["{a}", "{b}"]', output_fields=["*"])}
    client.upsert(ic.COLLECTION, [{k: v for k, v in old[a].items() if k != "sparse"}])  # 原样再写一次
    client.insert(ic.COLLECTION, [{**{k: v for k, v in old[b].items() if k != "sparse"}, "id": "测试"}])
    print(f"\n== 2. {a}原样 upsert 一次；插入“测试”，文字和{b}相同 ==")
    print(f"  {a}：{lookup(client, texts[a], a)}")
    print(f"  用{b}的文字去查：测试 {lookup(client, texts[b], '测试')}；{b} {lookup(client, texts[b], b)}")

    corpus = [texts[r["id"]] for r in records]
    print(f"\n== 3. 手算（k1={K1}，b={B}；Milvus Lite 返回的分数带负号）==")
    print(f"  统计量取全部 {len(corpus)} 条：{a} {bm25(corpus, texts[a], corpus.index(texts[a])):.1f}，"
          f"{b} {bm25(corpus, texts[b], corpus.index(texts[b])):.1f}")
    later = [texts[a], texts[b]]  # 后写入的两条：劳动法第四十四条和“测试”
    print(f"  统计量只取后写入的这两条：{a} {bm25(later, texts[a], 0):.1f}，测试 {bm25(later, texts[b], 1):.1f}")

    stats = ic.sync(client, records)
    print(f"\n== 4. 用 sync() 同步（删除 {'、'.join(stats['removed'])}，整体重写）==")
    print(f"  {a}：{lookup(client, texts[a], a)}；{b}：{lookup(client, texts[b], b)}")
    client.close()
    ic.release(Path(folder.name) / "laws.db")
    folder.cleanup()
