"""第三章第一节练习 1 参考答案：用英文提问，bge-m3 和 all-minilm 能不能找到对应的中文法条。

需要先下载 all-minilm：ollama pull all-minilm
运行（在项目根目录）：uv run python code/C3/work_06_cross_lingual.py
"""

from importlib import import_module

basics = import_module("06_embedding_basics")
dist = import_module("06_score_distribution")
models = import_module("06_compare_models")
# 问题集里第 1、5、9、14 题的英文说法：（题号，英文问题）
ENGLISH = [
    (1, "What is the maximum length of a probation period?"),
    (5, "How is overtime pay calculated for working on weekends without compensatory time off?"),
    (9, "How many days of maternity leave can a female employee take?"),
    (14, "How many days of annual leave do I get after working for 10 years?"),
]

if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    numbers = [n for n, _ in ENGLISH]
    targets = [gold[n - 1] for n in numbers]
    chinese = [items[n - 1]["question"] for n in numbers]
    english = [question for _, question in ENGLISH]
    print("正确条文在 141 条中排第几（中文提问 → 英文提问）")
    table = {}
    for model in [basics.EMBEDDING_MODEL, "all-minilm"]:
        zh = models.ranks(dist.similarity_matrix(chinese, chunks, model), targets)
        en = models.ranks(dist.similarity_matrix(english, chunks, model), targets)
        table[model] = list(zip(zh, en))
    for i, (number, question) in enumerate(ENGLISH):
        cells = "；".join(f"{model} {pair[i][0]} → {pair[i][1]}" for model, pair in table.items())
        print(f"第 {number:2d} 题  {cells}  {question}")
