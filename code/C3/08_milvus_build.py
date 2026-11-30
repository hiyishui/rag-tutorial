"""第三章第三节示例：用 Milvus Lite 建一个法条向量库——定义字段、建索引、写入 141 条法条。

本文件还提供本节其他脚本共用的常量和函数：数据库位置、集合名、打开数据库。
运行（在项目根目录）：uv run python code/C3/08_milvus_build.py
数据库在 data/C3/laws.db（一个文件夹），每次运行都会删掉旧库重建。
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 隐藏 gRPC 的提示日志（见本节“常见报错与排查”）；要在导入 pymilvus 之前设置

import shutil
import time
from importlib import import_module

from pymilvus import DataType, MilvusClient

dist = import_module("06_score_distribution")
basics, by_article = dist.basics, dist.by_article
DB = basics.ROOT / "data" / "C3" / "laws.db"
DB.parent.mkdir(parents=True, exist_ok=True)  # 上一级文件夹不存在时，MilvusClient 会报错
COLLECTION = "laws"


def create_laws_collection(client):
    """定义字段（schema）和索引，创建集合。max_length 按 UTF-8 字节计，一个汉字占 3 个字节。"""
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)  # 主键，形如“法规名#第X条”
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=1024)  # bge-m3 的向量
    schema.add_field("text", DataType.VARCHAR, max_length=4000)  # 条文原文
    schema.add_field("law", DataType.VARCHAR, max_length=200)  # 法规名
    schema.add_field("article", DataType.VARCHAR, max_length=50)  # 条号，如“第四十四条”
    schema.add_field("article_no", DataType.INT64)  # 条号的数字，如 44，方便按范围查
    schema.add_field("chapter", DataType.VARCHAR, max_length=500, nullable=True)  # 所属章节；不分章的法规没有，允许为空

    index_params = client.prepare_index_params()
    index_params.add_index(field_name="vector", index_type="FLAT", metric_type="COSINE")  # 暴力检索，余弦相似度
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)


def to_rows(chunks, vectors):
    """把条文块和向量拼成要写入的行，每行是一个字典，键和字段名一一对应。"""
    return [
        {
            "id": f"{c.metadata['title']}#{c.metadata['article']}",
            "vector": v.tolist(),
            "text": c.page_content,
            "law": c.metadata["title"],
            "article": c.metadata["article"],
            "article_no": by_article.chinese_number(c.metadata["article"][1:-1]),
            "chapter": c.metadata["chapter"],
        }
        for c, v in zip(chunks, vectors)
    ]


def open_client():
    """打开已经建好的库。新进程里，集合处于“未加载”状态，要先加载才能检索和查询。"""
    client = MilvusClient(str(DB))
    client.load_collection(COLLECTION)
    return client


if __name__ == "__main__":
    shutil.rmtree(DB, ignore_errors=True)  # Milvus Lite 的“.db”其实是一个文件夹，要用 rmtree 删除
    client = MilvusClient(str(DB))  # 传入本地路径，就会在本进程里启动 Milvus Lite
    create_laws_collection(client)

    print("== 1. 集合的字段与索引 ==")
    for field in client.describe_collection(COLLECTION)["fields"]:
        extra = "，主键" if field.get("is_primary") else "，允许为空" if field.get("nullable") else ""
        print(f"{field['name']:<11}{field['type'].name}{extra}  {field['params']}")
    index = client.describe_index(COLLECTION, "vector")
    print(f"vector 字段的索引：{index['index_type']}，度量方式 {index['metric_type']}")

    chunks, items, gold = dist.load_corpus()
    start = time.perf_counter()
    vectors = basics.normalize(basics.embed([c.page_content for c in chunks]))
    embed_s = time.perf_counter() - start
    rows = to_rows(chunks, vectors)
    start = time.perf_counter()
    result = client.insert(COLLECTION, rows)
    insert_s = time.perf_counter() - start

    print("\n== 2. 写入 ==")
    print("其中一行（text 只显示前 30 个字，vector 只显示前 3 个数）：")
    for key, value in rows[43].items():
        if key == "text":
            value = f"{value[:30]}…（共 {len(value)} 字）".replace("\n", "⏎")
        elif key == "vector":
            value = f"[{', '.join(f'{x:.4f}' for x in value[:3])}, …]（共 {len(value)} 个数）"
        print(f"  {key}: {value}")
    print(f"写入 {result['insert_count']} 行；生成向量用时 {embed_s:.1f} s，写入用时 {insert_s:.2f} s")
    print(f"集合统计：{client.get_collection_stats(COLLECTION)}")
    print(f"数据库文件夹 {DB.relative_to(basics.ROOT)} 里的内容：{sorted(p.name for p in DB.iterdir())}")
