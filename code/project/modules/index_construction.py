"""索引构建模块：把 laws.jsonl 写进 Milvus Lite，建稠密向量和 BM25 两路索引（第八章第三节）。

索引里只放检索和过滤要用的字段；条文全文和其余元数据以 laws.jsonl 为准，检索到 id 后回那里取。
数据库在 data/project/laws.db（一个文件夹），不提交，随时可以用 build-index --rebuild 重建。
"""

import os

os.environ.setdefault("GRPC_VERBOSITY", "ERROR")  # 隐藏 gRPC 的提示日志，要在导入 pymilvus 之前设置（第三章第三节）

import hashlib
import json
import time

import jieba
from openai import OpenAI
from pymilvus import DataType, Function, FunctionType, MilvusClient

import config

jieba.setLogLevel(60)  # 不打印 jieba 加载词典的日志；Milvus Lite 的 BM25 分词用的就是这个包
COLLECTION = "laws"
DIM = 1024  # bge-m3 的向量维数；换用维数不同的嵌入模型时要改这里，并用 --rebuild 重建
BATCH = 32  # 每次请求最多送 32 段文字去算向量
embedding_client = OpenAI(base_url=config.EMBEDDING_BASE_URL, api_key=config.EMBEDDING_API_KEY)


def load_records(path=config.LAWS):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def search_text(record):
    """建索引用的文字：第一行是出处（法规全称，分章节的再加章、节），下面是原文。即第四章第五节的上下文增强。"""
    where = "".join(f" {x}" for x in (record["chapter"], record["section"]) if x)
    return f"《{record['law']}》{where}\n{record['text']}"


def to_row(record):
    """一条记录写进索引的样子（不含向量）。日期存成 20250901 这样的整数，方便按范围过滤。"""
    row = {"id": record["id"], "search_text": search_text(record), "short": record["short"],
           "number": record["number"], "level": record["level"], "effective": int(record["effective"].replace("-", ""))}
    content = json.dumps([config.EMBEDDING_MODEL, row], ensure_ascii=False, sort_keys=True)
    row["fingerprint"] = hashlib.sha256(content.encode("utf-8")).hexdigest()  # 嵌入模型也算在内：换了模型，向量都要重算
    return row


def embed(texts):
    """调用嵌入模型，返回向量列表。第一批算完就核对维数，不对立刻停下。"""
    vectors = []
    for i in range(0, len(texts), BATCH):
        resp = embedding_client.embeddings.create(model=config.EMBEDDING_MODEL, input=texts[i:i + BATCH])
        vectors += [item.embedding for item in resp.data]
        if len(vectors[0]) != DIM:
            raise ValueError(f"{config.EMBEDDING_MODEL} 的向量是 {len(vectors[0])} 维，索引是 {DIM} 维："
                             "请修改 DIM，再用 --rebuild 重建")
    return vectors


def count_tokens(text):
    """这段文字送进嵌入模型是多少个 token；服务没有返回用量时为 None。"""
    usage = embedding_client.embeddings.create(model=config.EMBEDDING_MODEL, input=[text]).usage
    return usage.prompt_tokens if usage else None


def create_collection(client):
    schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)  # 如“劳动合同法第三十九条”
    schema.add_field("search_text", DataType.VARCHAR, max_length=8192, enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba"})  # 出处 + 原文；max_length 按字节算，一个汉字 3 字节
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)  # 由下面的 BM25 函数根据 search_text 生成，不用自己写
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=DIM)  # 嵌入模型对 search_text 算出的向量
    schema.add_field("short", DataType.VARCHAR, max_length=100)  # 法规简称：条号直达、按法规过滤
    schema.add_field("number", DataType.INT64, nullable=True)  # 条号；附录、附件和决定为空
    schema.add_field("level", DataType.VARCHAR, max_length=50)  # 效力级别
    schema.add_field("effective", DataType.INT64)  # 施行日期
    schema.add_field("fingerprint", DataType.VARCHAR, max_length=64)  # 内容指纹，增量更新时比对
    schema.add_function(Function(name="bm25", function_type=FunctionType.BM25,
                                 input_field_names=["search_text"], output_field_names=["sparse"]))
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="FLAT", metric_type="COSINE")  # 暴力检索（第三章第二节）
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)


def open_client(path=config.INDEX_DB):
    """打开数据库；集合已经存在时加载它，新进程里要先加载才能检索。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    client = MilvusClient(str(path))
    if client.has_collection(COLLECTION):
        client.load_collection(COLLECTION)
    return client


def release(path):
    """停掉 Milvus Lite 为这个数据库开的服务。删除数据库文件夹之前要先调用，否则程序退出时它还会把文件写回去。"""
    from milvus_lite.server_manager import server_manager_instance  # Milvus Lite 专有：每个数据库路径一个进程内的服务

    server_manager_instance.release_server(str(path))


def indexed(client):
    """索引里现有的 {id: 指纹}。"""
    return {r["id"]: r["fingerprint"] for r in client.query(COLLECTION, filter='id != ""', output_fields=["id", "fingerprint"])}


def sync(client, records, rebuild=False):
    """让索引和 records 一致，返回统计。rebuild=True 时所有向量重算。

    向量只给新增的、内容变了的记录重算，其余沿用旧索引里的；但只要有变化，就删掉集合、一次写入全部记录。
    不用 upsert 和 delete 只改变了的几条：Milvus Lite 3.2.2 里，建库后再写入的记录另算一套 BM25 统计量，分数会失真。
    """
    old = {}
    if client.has_collection(COLLECTION) and not rebuild:
        old = {r["id"]: r for r in client.query(COLLECTION, filter='id != ""', output_fields=["id", "fingerprint", "dense"])}
    rows = [to_row(r) for r in records]
    todo = [row for row in rows if old.get(row["id"], {}).get("fingerprint") != row["fingerprint"]]
    ids = {row["id"] for row in rows}
    stats = {"added": [r["id"] for r in todo if r["id"] not in old], "updated": [r["id"] for r in todo if r["id"] in old],
             "removed": [i for i in old if i not in ids], "embed_s": 0.0, "write_s": 0.0}
    if old and not todo and not stats["removed"]:
        return stats  # 没有任何变化，不动索引
    start = time.perf_counter()
    for row, vector in zip(todo, embed([row["search_text"] for row in todo])):
        row["dense"] = vector
    for row in rows:
        row.setdefault("dense", list(old.get(row["id"], {}).get("dense", [])))  # 没变的记录沿用旧向量
    stats["embed_s"], start = time.perf_counter() - start, time.perf_counter()
    if client.has_collection(COLLECTION):
        client.drop_collection(COLLECTION)
    create_collection(client)
    client.insert(COLLECTION, rows)  # 一次写入全部记录，BM25 的统计才是整个集合的
    stats["write_s"] = time.perf_counter() - start
    return stats


def self_check(client, records):
    """用每条记录自己去查：向量这一路用它的向量，BM25 这一路用它的检索文字，第一名都应该是它自己。返回没通过的。"""
    ids = [r["id"] for r in records]
    vectors = {r["id"]: r["dense"] for r in client.query(COLLECTION, filter='id != ""', output_fields=["id", "dense"])}
    texts = [search_text(r) for r in records]
    failed = {"dense": [], "sparse": []}
    for field, queries in (("dense", [vectors[i] for i in ids]), ("sparse", texts)):
        for k in range(0, len(ids), 100):
            hits = client.search(COLLECTION, data=queries[k:k + 100], anns_field=field, limit=1, output_fields=["id"])
            failed[field] += [(i, h[0]["id"]) for i, h in zip(ids[k:k + 100], hits) if h[0]["id"] != i]
    return failed
