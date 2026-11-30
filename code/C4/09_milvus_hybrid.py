"""第四章第一节示例：在 Milvus 里做混合检索——内置的 BM25 全文检索加上向量检索，用 RRF 融合。

在 data/C4/hybrid.db 里建一个集合：text 字段由 Milvus 自己分词、算 BM25；dense 字段存 bge-m3 的向量。
然后核对 Milvus 的结果和 09_bm25.py、09_fusion.py 的手写版是否一致。
运行（在项目根目录）：uv run python code/C4/09_milvus_hybrid.py
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见第三章第三节

import shutil
from importlib import import_module

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient

fusion = import_module("09_fusion")
lexical, dist = fusion.lexical, fusion.dist
DB = lexical.ROOT / "data" / "C4" / "hybrid.db"
COLLECTION = "laws_hybrid"
RRF = Function(name="rrf", input_field_names=[], function_type=FunctionType.RERANK,
               params={"reranker": "rrf", "k": fusion.RRF_K})


def create_collection(client):
    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)
    schema.add_field("text", DataType.VARCHAR, max_length=4000, enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba"})  # 写入时用 jieba 分词，供 BM25 使用
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)  # 由下面的 BM25 函数自动生成，不用自己写入
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="FLAT", metric_type="COSINE")
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)


def hybrid_search(client, question, vector, limit):
    """两路各取前 TOP_N 名，用 RRF 融合。BM25 这一路直接传问题原文，Milvus 自己分词。"""
    requests = [AnnSearchRequest(data=[question], anns_field="sparse", param={}, limit=fusion.TOP_N),
                AnnSearchRequest(data=[vector], anns_field="dense", param={}, limit=fusion.TOP_N)]
    return client.hybrid_search(COLLECTION, requests, ranker=RRF, limit=limit, output_fields=["id"])[0]


if __name__ == "__main__":
    shutil.rmtree(DB, ignore_errors=True)
    DB.parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(str(DB))
    create_collection(client)
    chunks, items, gold = dist.load_corpus()
    names = lexical.names_of(chunks)
    vectors = dist.basics.normalize(dist.basics.embed([c.page_content for c in chunks]))
    client.insert(COLLECTION, [{"id": name, "text": c.page_content, "dense": v.tolist()}
                               for name, c, v in zip(names, chunks, vectors)])  # 只写 text 和 dense，sparse 自动生成

    print("== 1. Milvus 的 BM25 全文检索 ==")
    question = "哪一条规定了百分之三百的工资报酬？"
    hits = client.search(COLLECTION, data=[question], anns_field="sparse", limit=3, output_fields=["id"])[0]
    print(f"问题：{question}")
    for hit in hits:
        print(f"  {hit['distance']:.2f}  {hit['id']}")

    questions, golds = fusion.load_questions(chunks, items, gold)
    bm25 = lexical.BM25([c.page_content for c in chunks])
    query_vectors = dist.basics.normalize(dist.basics.embed(questions))
    same_bm25 = same_rrf = 0
    ranks = []
    for question, g, qv in zip(questions, golds, query_vectors):
        lex = bm25.scores(question)
        hits = client.search(COLLECTION, data=[question], anns_field="sparse", limit=fusion.TOP_N, output_fields=["id"])[0]
        same_bm25 += [h["id"] for h in hits] == [names[i] for i in fusion.top(lex)]
        fused = hybrid_search(client, question, qv.tolist(), fusion.TOP_N)
        order, scores = fusion.rrf([fusion.top(lex), fusion.top(qv @ vectors.T)])
        # 比较前 3 名的分数：分数相同的两条，先后顺序可能不同
        same_rrf += [round(h["distance"], 6) for h in fused[:3]] == [round(scores[i], 6) for i in order[:3]]
        ids = [h["id"] for h in fused]
        ranks.append(ids.index(names[g]) + 1 if names[g] in ids else None)

    print(f"\n== 2. 和手写版核对（{len(questions)} 个问题）==")
    print(f"BM25 前 {fusion.TOP_N} 名与手写版完全相同：{same_bm25}/{len(questions)}")
    print(f"混合检索前 3 名的分数与手写 RRF 完全相同：{same_rrf}/{len(questions)}")
    print(f"混合检索 第 1 名命中数 / 前 3 名命中数 / MRR：{fusion.summary(ranks)}")

    print("\n== 3. 混合检索的结果 ==")
    for k in [4, 17]:  # 第 5 题和第 18 题
        print(f"问题：{questions[k]}")
        for hit in hybrid_search(client, questions[k], query_vectors[k].tolist(), 3):
            mark = "  ← 正确条文" if hit["id"] == names[golds[k]] else ""
            print(f"  {hit['distance']:.4f}  {hit['id']}{mark}")
