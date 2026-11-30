"""第三章第三节示例：在法条库里检索——向量检索、带过滤条件的向量检索、按条件查询、按主键取。

先运行 08_milvus_build.py 建库。
运行（在项目根目录）：uv run python code/C3/08_milvus_search.py
"""

from importlib import import_module

build = import_module("08_milvus_build")
basics, COLLECTION = build.basics, build.COLLECTION


def embed_query(question):
    """问题变成向量（归一化），转成 Milvus 接受的 Python 列表。"""
    return basics.normalize(basics.embed([question]))[0].tolist()


def show(hits):
    for hit in hits:
        entity = hit["entity"]
        print(f"  {hit['distance']:.3f}  《{entity['law']}》{entity['article']}")


if __name__ == "__main__":
    client = build.open_client()

    print("== 1. 向量检索 ==")
    question = "试用期最长能约定多久？"
    results = client.search(COLLECTION, data=[embed_query(question)], limit=3, output_fields=["law", "article"])
    print(f"问题：{question}")
    print(f"返回 {len(results)} 组结果（每个查询向量一组），第一组的第一条：{results[0][0]}")
    show(results[0])

    print("\n== 2. 带过滤条件的向量检索 ==")
    question = "年假没休，公司要怎么补偿？"
    print(f"问题：{question}")
    print("不加过滤：")
    show(client.search(COLLECTION, data=[embed_query(question)], limit=3, output_fields=["law", "article"])[0])
    law_filter = 'law == "中华人民共和国劳动法"'
    print(f"只在《劳动法》里找（filter='{law_filter}'）：")
    show(client.search(COLLECTION, data=[embed_query(question)], limit=3, output_fields=["law", "article"],
                       filter=law_filter)[0])

    print("\n== 3. 按条件查询（不用向量）==")
    condition = 'law == "中华人民共和国劳动法" and article_no >= 41 and article_no <= 44'
    rows = client.query(COLLECTION, filter=condition, output_fields=["article", "chapter"])
    print(f"filter='{condition}'，查到 {len(rows)} 行：")
    for row in rows:
        print(f"  {row}")
    for condition in ["", "chapter is null", 'law like "%条例"']:
        count = client.query(COLLECTION, filter=condition, output_fields=["count(*)"])[0]["count(*)"]
        print(f"filter='{condition}' 的行数：{count}")

    print("\n== 4. 按主键取 ==")
    row = client.get(COLLECTION, ids=["中华人民共和国劳动法#第四十四条"], output_fields=["text"])[0]
    print(f"{row['id']}：{row['text'][:40]}…".replace("\n", "⏎"))
