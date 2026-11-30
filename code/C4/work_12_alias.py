"""第四章第四节练习 1 参考答案：用户写的法规简称不在简称表里，会怎样？

比较两种识别法规名的做法：查简称表（12_query_construction.find_law），和让大模型从库里的法规中选一个（12_metadata_filter.extract_law）。
运行（在项目根目录）：uv run python code/C4/work_12_alias.py
"""

from importlib import import_module

qc = import_module("12_query_construction")
mf = import_module("12_metadata_filter")
QUESTIONS = ["带薪年假条例第五条讲了什么？", "超龄规定第9条讲了什么？", "退休返聘那个规定第十二条说了什么？",
             "劳动合同法第四十七条是怎么规定的？"]

if __name__ == "__main__":
    for question in QUESTIONS:
        law, number, mention = qc.parse_article(question)
        print(f"{question}\n  问题里写的法规名：{mention}；简称表：{law or '找不到'}；大模型：{mf.extract_law(question) or 'null'}")
