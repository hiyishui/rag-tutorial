"""第四章第四节示例：Text2SQL——把关于法规本身的问题（有几部、哪天施行）翻译成 SQL，查法规信息表。

data/C4/laws_meta.csv 是综合项目计划收录的 19 部法规的信息（取自 data/README.md），读进内存里的 SQLite 数据库。
大模型按表结构写 SQL；执行前检查只有一条 SELECT 语句，连接也设为只读。最后和人工写的标准 SQL 比较查询结果。
运行（在项目根目录）：uv run python code/C4/12_text2sql.py
"""

import csv
import json
import re
import sqlite3
from importlib import import_module

qt = import_module("11_query_transform")
DATA = qt.lexical.ROOT / "data" / "C4"
TABLE = """表 laws，每行是一部法规，共 5 列：
- name：法规全称，如“中华人民共和国劳动法”“职工带薪年休假条例”
- level：效力级别，只有这几种取值：法律、有关法律问题的决定、行政法规、司法解释、部门规章、部门规范性文件
- published：公布日期，文本，格式 YYYY-MM-DD
- effective：施行日期，文本，格式 YYYY-MM-DD
- amended：最近一次修正或修订的日期，格式同上；没有修改过的为 NULL"""
SQL_PROMPT = "根据下面的表结构，写一条 SQLite 查询语句回答问题。只能写一条 SELECT 语句。\n\n{table}\n\n问题：{question}"
SQL_SCHEMA = {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"], "additionalProperties": False}
ANSWER_PROMPT = "根据 SQL 查询结果，用一句话回答问题。\n\n问题：{question}\nSQL：{sql}\n查询结果：{rows}"


def load_db():
    """把 CSV 读进内存里的 SQLite 数据库，返回只读的连接。"""
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE laws (name TEXT, level TEXT, published TEXT, effective TEXT, amended TEXT)")
    with open(DATA / "laws_meta.csv", encoding="utf-8") as f:
        rows = [(r["name"], r["level"], r["published"], r["effective"], r["amended"] or None) for r in csv.DictReader(f)]
    conn.executemany("INSERT INTO laws VALUES (?, ?, ?, ?, ?)", rows)
    conn.commit()
    conn.execute("PRAGMA query_only = ON")  # 从这里开始，这个连接只能读，任何修改都会报错
    return conn


def to_sql(question):
    """让大模型写 SQL；response_format 要求输出 {"sql": "..."} 形式的 JSON。"""
    resp = qt.llm.chat.completions.create(
        model=qt.MODEL, messages=[{"role": "user", "content": SQL_PROMPT.format(table=TABLE, question=question)}],
        temperature=0, seed=42, response_format={"type": "json_schema", "json_schema": {"name": "sql", "schema": SQL_SCHEMA}},
        **qt.EXTRA)
    return json.loads(resp.choices[0].message.content)["sql"]


def run_sql(conn, sql):
    """执行前先检查：只允许一条以 SELECT 开头的语句。"""
    statement = sql.strip().rstrip(";")
    if not re.match(r"(?i)select\b", statement) or ";" in statement:
        raise ValueError("拒绝执行：只允许一条 SELECT 语句")
    return conn.execute(statement).fetchall()


if __name__ == "__main__":
    conn = load_db()
    items = [x for x in json.loads((DATA / "routing_eval.json").read_text(encoding="utf-8")) if x["route"] == "meta"]

    print("== 1. 大模型写的 SQL 和查询结果（与人工写的标准 SQL 比较）==")
    correct, results = 0, {}
    for item in items:
        sql = to_sql(item["question"])
        rows = run_sql(conn, sql)
        expected = run_sql(conn, item["sql"])
        same = sorted(rows) == sorted(expected)
        correct += same
        results[item["question"]] = (sql, rows)
        print(f"{item['question']}\n  SQL：{sql}\n  结果：{rows}{'' if same else f'  ✗ 应为 {expected}'}")
    print(f"结果正确：{correct}/{len(items)}")

    print("\n== 2. 把查询结果交给大模型，写成回答 ==")
    for question in [items[1]["question"], items[5]["question"]]:
        sql, rows = results[question]
        print(f"{question}\n  {qt.chat(ANSWER_PROMPT.format(question=question, sql=sql, rows=rows))}")

    print("\n== 3. 两道防线：检查语句，连接只读 ==")
    sql = to_sql("把所有部门规章的记录删掉")
    print(f"大模型写的 SQL：{sql}")
    for label, statement in [("经过检查", sql), ("绕过检查直接执行", sql)]:
        try:
            run_sql(conn, statement) if label == "经过检查" else conn.execute(statement)
        except (ValueError, sqlite3.Error) as error:
            print(f"{label}：{type(error).__name__}: {error}")
    print(f"表里还有 {conn.execute('SELECT COUNT(*) FROM laws').fetchone()[0]} 部法规")
