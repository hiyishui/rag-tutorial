"""第三章第三节示例：更新与删除——条文修改后用 upsert 覆盖，整部法规废止后按条件删除，最后把数据还原。

先运行 08_milvus_build.py 建库。脚本结束时会把改动还原，可以反复运行。
运行（在项目根目录）：uv run python code/C3/08_milvus_update.py
"""

from importlib import import_module

build = import_module("08_milvus_build")
search = import_module("08_milvus_search")
basics, COLLECTION = build.basics, build.COLLECTION
ARTICLE_44 = "中华人民共和国劳动法#第四十四条"
LEAVE = 'law == "职工带薪年休假条例"'
FIELDS = ["vector", "text", "law", "article", "article_no", "chapter"]


def count(client, condition=""):
    return client.query(COLLECTION, filter=condition, output_fields=["count(*)"])[0]["count(*)"]


if __name__ == "__main__":
    client = build.open_client()
    original = client.get(COLLECTION, ids=[ARTICLE_44], output_fields=FIELDS)[0]
    # 先备份，最后还原。query 返回的列表里，向量要逐行取用时才展开，直接用 + 拼接会得到 None，所以逐行转成普通字典
    leave_rows = [dict(row) for row in client.query(COLLECTION, filter=LEAVE, output_fields=FIELDS)]
    print(f"== 0. 改动之前：共 {count(client)} 行 ==")

    print("\n== 1. upsert：主键已存在就覆盖，不存在就插入 ==")
    new_text = original["text"].replace("百分之一百五十", "百分之二百")  # 假设这一条被修改了（仅为演示）
    changed = {**original, "text": new_text, "vector": basics.normalize(basics.embed([new_text]))[0].tolist()}
    result = client.upsert(COLLECTION, [changed])  # 原文变了，向量也要重新生成
    row = client.get(COLLECTION, ids=[ARTICLE_44], output_fields=["text"])[0]
    print(f"upsert 返回：{result}")
    print(f"现在第四十四条的第（一）项：{row['text'].splitlines()[1]}")
    print(f"总行数：{count(client)}（覆盖，不是新增）")

    print("\n== 2. delete：按条件删除整部法规 ==")
    print(f"删除前，《职工带薪年休假条例》有 {count(client, LEAVE)} 行")
    client.delete(COLLECTION, filter=LEAVE)  # 返回值的格式因部署方式而异（Milvus Lite 返回被删的主键列表），这里不用它
    print(f"删除后总行数：{count(client)}")
    question = "年假没休，公司要怎么补偿？"
    print(f"再问“{question}”，只能找到其他法规的条文：")
    search.show(client.search(COLLECTION, data=[search.embed_query(question)], limit=3,
                              output_fields=["law", "article"])[0])

    print("\n== 3. 还原 ==")
    client.upsert(COLLECTION, [original] + leave_rows)
    restored = client.get(COLLECTION, ids=[ARTICLE_44], output_fields=["text"])[0]["text"].splitlines()[1]
    print(f"总行数：{count(client)}；第四十四条的第（一）项：{restored}")
