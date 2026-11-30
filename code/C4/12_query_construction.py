"""第四章第四节示例：查询构建——把问题里的条号、法规名翻译成数据库能直接执行的查询。

本文件在 data/C4/routing.db 里建一个带元数据的集合（法规名、条号、条号数字，加上 BM25 和向量两路检索），
定义解析条号、识别法规名、按条号直达、带过滤条件的混合检索等函数，供本节其他脚本复用。
直接运行时，演示从问题里解析条号、按条号直达，并和混合检索 + 重排对比。
运行（在项目根目录）：uv run python code/C4/12_query_construction.py
"""

import logging
import os

logging.getLogger("torch.distributed.elastic.multiprocessing.redirects").setLevel(logging.ERROR)  # 见 10_cross_encoder.py
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见第三章第三节

import re  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from importlib import import_module  # noqa: E402

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient  # noqa: E402

qt = import_module("11_query_transform")
milvus_hybrid = import_module("09_milvus_hybrid")
cross, fusion, lexical, dist = qt.cross, qt.fusion, qt.lexical, qt.dist
basics, by_article = dist.basics, dist.by_article
DB = lexical.ROOT / "data" / "C4" / "routing.db"
COLLECTION = "laws_meta"
ALIASES = {  # 问题里可能出现的写法 → 库里的法规全称
    "中华人民共和国劳动法": "中华人民共和国劳动法", "劳动法": "中华人民共和国劳动法",
    "职工带薪年休假条例": "职工带薪年休假条例", "带薪年休假条例": "职工带薪年休假条例", "年休假条例": "职工带薪年休假条例",
    "超龄劳动者基本权益保障暂行规定": "超龄劳动者基本权益保障暂行规定", "超龄劳动者规定": "超龄劳动者基本权益保障暂行规定",
}
LAWS = sorted(set(ALIASES.values()))
# 条号前面可以带法规名，如“劳动法第四十四条”“《职工带薪年休假条例》第3条”
ARTICLE = re.compile(r"(?:《?(?P<law>[\u4e00-\u9fa5]{2,40}?(?:法|条例|规定|办法|决定))》?)?第(?P<num>[零一二三四五六七八九十百0-9]+)条")


def find_law(text):
    """在一段文字里找法规名（全称或简称），返回库里的全称；找不到返回 None。先匹配长的写法。"""
    for alias in sorted(ALIASES, key=len, reverse=True):
        if alias in text:
            return ALIASES[alias]
    return None


def parse_article(question):
    """解析问题里的条号。没有条号时返回 None；有时返回（法规全称或 None，条号数字，问题里写的法规名或 None）。"""
    m = ARTICLE.search(question)
    if not m:
        return None
    num, mention = m.group("num"), m.group("law")
    number = int(num) if num.isdigit() else by_article.chinese_number(num)
    return (find_law(mention) if mention else None), number, mention


def build(chunks):
    """重建集合并写入全部条文，返回 MilvusClient。"""
    shutil.rmtree(DB, ignore_errors=True)
    DB.parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(str(DB))
    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)  # 形如“《法规名》第X条”
    schema.add_field("law", DataType.VARCHAR, max_length=200)  # 法规全称
    schema.add_field("article", DataType.VARCHAR, max_length=50)  # 条号，如“第四十四条”
    schema.add_field("article_no", DataType.INT64)  # 条号的数字，如 44
    schema.add_field("text", DataType.VARCHAR, max_length=4000, enable_analyzer=True, analyzer_params={"tokenizer": "jieba"})
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)  # 由 BM25 函数自动生成
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="FLAT", metric_type="COSINE")
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)
    vectors = basics.normalize(basics.embed([c.page_content for c in chunks]))
    client.insert(COLLECTION, [{"id": f"《{c.metadata['title']}》{c.metadata['article']}", "law": c.metadata["title"],
                                "article": c.metadata["article"], "article_no": by_article.chinese_number(c.metadata["article"][1:-1]),
                                "text": c.page_content, "dense": v.tolist()} for c, v in zip(chunks, vectors)])
    return client


def lookup(client, number, law=None):
    """按条号直达：只用过滤条件查，不算相似度。law 为 None 时返回各部法规里的这一条。"""
    condition = f"article_no == {number}" + (f' and law == "{law}"' if law else "")  # law 只会是 LAWS 里的全称，number 是整数
    return client.query(COLLECTION, filter=condition, output_fields=["law", "article", "text"])


def search(client, question, law=None):
    """混合检索：BM25 和向量两路各取前 20 名，RRF 融合后返回前 20 条（id，条文）。给出 law 时，两路都只在这部法规里找。"""
    condition = f'law == "{law}"' if law else None
    vector = basics.normalize(basics.embed([question]))[0].tolist()
    requests = [AnnSearchRequest(data=[question], anns_field="sparse", param={}, limit=fusion.TOP_N, expr=condition),
                AnnSearchRequest(data=[vector], anns_field="dense", param={}, limit=fusion.TOP_N, expr=condition)]
    hits = client.hybrid_search(COLLECTION, requests, ranker=milvus_hybrid.RRF, limit=fusion.TOP_N, output_fields=["text"])[0]
    return [(hit["id"], hit["entity"]["text"]) for hit in hits]


def search_and_rerank(client, reranker, question, law=None):
    """混合检索后用问题重排，返回按重排分数从高到低的（id，分数）列表。"""
    hits = search(client, question, law)
    order, scores = cross.rerank(reranker, question, [text for _, text in hits])
    return [(hits[j][0], float(scores[j])) for j in order]


if __name__ == "__main__":
    chunks, _, _ = dist.load_corpus()
    client = build(chunks)
    examples = ["劳动法第四十四条规定了什么？", "第七十九条讲的是什么？", "年休假条例第3条是怎么规定的？",
                "第九条讲的是什么？", "劳动合同法第四十七条是怎么规定的？", "哪一条规定了百分之三百的工资报酬？"]

    print("== 1. 解析条号，按条号直达 ==")
    for question in examples:
        parsed = parse_article(question)
        if parsed is None:
            print(f"{question} → 没有条号，交给检索")
            continue
        law, number, mention = parsed
        if mention and law is None:
            print(f"{question} → 法规“{mention}”不在库中，不能直达")
            continue
        start = time.perf_counter()
        rows = lookup(client, number, law)
        ms = (time.perf_counter() - start) * 1000
        print(f"{question} → 法规：{law or '未指明'}，条号：{number}；查到 {len(rows)} 条（{ms:.1f} ms）")
        for row in rows:
            print(f"  《{row['law']}》{row['article']}　{row['text'].splitlines()[0][len(row['article']) + 1:][:30]}…")  # 只看第一行

    print("\n== 2. 同样两个问题，交给混合检索 + 重排 ==")
    reranker = cross.load_reranker()
    reranker.predict([("预热", "预热")])  # 第一次调用要加载、编译，不计入用时
    for question, target in [(examples[0], "《中华人民共和国劳动法》第四十四条"), (examples[1], "《中华人民共和国劳动法》第七十九条")]:
        start = time.perf_counter()
        hits = search(client, question)
        order, _ = cross.rerank(reranker, question, [text for _, text in hits])
        seconds = time.perf_counter() - start
        ids = [doc_id for doc_id, _ in hits]
        print(f"{question} 正确条文：混合检索第 {ids.index(target) + 1} 名，"
              f"重排后第 {[ids[j] for j in order].index(target) + 1} 名（检索加重排 {seconds:.2f} s）")
