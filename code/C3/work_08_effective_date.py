"""第三章第三节练习 3 参考答案：给法条加上“施行日期”字段，按日期过滤掉当时还没施行的法规。

在 data/C3/laws.db 里另建一个集合 laws_dated，字段比 08_milvus_build.py 多一个 effective_date。
运行（在项目根目录）：uv run python code/C3/work_08_effective_date.py
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 要在导入 pymilvus 之前设置，见 08_milvus_build.py

from importlib import import_module

from pymilvus import DataType, MilvusClient

build = import_module("08_milvus_build")
search = import_module("08_milvus_search")
COLLECTION = "laws_dated"
# 施行日期写成 8 位整数，方便用 <=、>= 比较；日期来自 data/README.md 的语料表
EFFECTIVE = {"中华人民共和国劳动法": 19950101, "职工带薪年休假条例": 20080101, "超龄劳动者基本权益保障暂行规定": 20260701}


def create_dated_collection(client):
    """和 08_milvus_build.py 的字段相同，只多一个 effective_date。"""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("text", DataType.VARCHAR, max_length=4000)
    schema.add_field("law", DataType.VARCHAR, max_length=200)
    schema.add_field("article", DataType.VARCHAR, max_length=50)
    schema.add_field("article_no", DataType.INT64)
    schema.add_field("chapter", DataType.VARCHAR, max_length=500, nullable=True)
    schema.add_field("effective_date", DataType.INT64)  # 新增：施行日期，如 20260701
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)


if __name__ == "__main__":
    client = MilvusClient(str(build.DB))
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    create_dated_collection(client)
    chunks, items, gold = build.dist.load_corpus()
    vectors = build.basics.normalize(build.basics.embed([c.page_content for c in chunks]))
    rows = [{**row, "effective_date": EFFECTIVE[row["law"]]} for row in build.to_rows(chunks, vectors)]
    client.insert(COLLECTION, rows)

    question = "我退休后被原单位返聘，加班有加班费吗？"
    query_vector = search.embed_query(question)
    print(f"问题：{question}")
    for condition in ["", "effective_date <= 20260301"]:
        print(f"filter='{condition}'：")
        search.show(client.search(COLLECTION, data=[query_vector], limit=3, filter=condition,
                                  output_fields=["law", "article"])[0])
