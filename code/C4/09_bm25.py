"""第四章第一节示例：手写 BM25——看它怎样逐字匹配，又为什么对不上口语问法。

分词方式和参数与 Milvus Lite 3.2.2 内置的 BM25 相同，09_milvus_hybrid.py 会核对两者的结果。
运行（在项目根目录）：uv run python code/C4/09_bm25.py
"""

import math
import sys
import warnings
from collections import Counter
from importlib import import_module
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore", category=SyntaxWarning)  # jieba 0.42.1 的源码在 Python 3.12 下会触发转义写法警告，不影响使用
import jieba  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]  # code/C4/xxx.py 向上两级是项目根目录
sys.path.insert(0, str(ROOT / "code" / "C3"))  # 把 code/C3 加进模块搜索路径，复用第三章的 load_corpus
dist = import_module("06_score_distribution")
jieba.setLogLevel(60)  # 不打印 jieba 加载词典时的日志
K1, B = 1.5, 0.75  # 与 Milvus Lite 3.2.2 的默认值相同


def tokenize(text):
    """与 Milvus Lite 的 jieba 分词器相同：搜索模式（长词再切出其中的短词），去掉空白，英文转小写。"""
    return [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip()]


class BM25:
    def __init__(self, texts, tokenizer=tokenize):
        self.tokenize = tokenizer  # 练习 1 会换成 jieba 的精确模式
        self.docs = [Counter(tokenizer(t)) for t in texts]  # 每段文字：词 → 出现次数
        self.lengths = [sum(d.values()) for d in self.docs]  # 每段文字有几个词
        self.avgdl = sum(self.lengths) / len(self.docs)
        self.df = Counter(term for d in self.docs for term in d)  # 每个词出现在几段文字里

    def idf(self, term):
        n, df = len(self.docs), self.df[term]
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def term_score(self, term, i):
        """一个词对第 i 段文字的得分贡献：IDF × 词频的饱和函数（文字越长，打的折扣越大）。"""
        tf, dl = self.docs[i][term], self.lengths[i]
        return self.idf(term) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / self.avgdl))

    def scores(self, query):
        """问题和每段文字的 BM25 分数。问题里重复出现的词按次数计；文字里没有的词贡献为 0。"""
        terms = Counter(self.tokenize(query))
        return np.array([sum(n * self.term_score(t, i) for t, n in terms.items() if t in self.docs[i])
                         for i in range(len(self.docs))])


def names_of(chunks):
    return [f"《{c.metadata['title']}》{c.metadata['article']}" for c in chunks]


if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    bm25, names = BM25([c.page_content for c in chunks]), names_of(chunks)

    print("== 1. 分词：问题和条文都先切成词 ==")
    for text in ["哪一条规定了百分之三百的工资报酬？", "周末加班没有调休，加班费怎么算？"]:
        print(f"{text} → {' / '.join(tokenize(text))}")
    print(f"{len(chunks)} 条法条，平均每条 {bm25.avgdl:.0f} 个词，一共 {len(bm25.df)} 个不同的词")

    print("\n== 2. IDF：越少见的词，区分度越高 ==")
    for term in ["的", "劳动者", "工资", "补休", "百分之三", "加班费"]:
        print(f"{term:<5} 出现在 {bm25.df[term]:3d} 条里，IDF = {bm25.idf(term):.2f}")

    print("\n== 3. 得分明细：问题里的每个词各贡献多少分 ==")
    question = "哪一条规定了百分之三百的工资报酬？"
    scores = bm25.scores(question)
    print(f"问题：{question}")
    for i in np.argsort(-scores)[:3]:
        parts = [f"{t} {bm25.term_score(t, i):.2f}" for t in dict.fromkeys(tokenize(question)) if t in bm25.docs[i]]
        print(f"{scores[i]:6.2f}  {names[i]}（{bm25.lengths[i]} 个词）= {' + '.join(parts)}")

    print("\n== 4. 口语问法：问题里的词，正确条文里几乎都没有 ==")
    for k in [4, 14]:  # 问题集的第 5、15 题
        question, g = items[k]["question"], gold[k]
        scores = bm25.scores(question)
        shared = [t for t in dict.fromkeys(tokenize(question)) if t in bm25.docs[g]]
        print(f"问题：{question}")
        print(f"  正确条文 {names[g]} 排第 {int((scores >= scores[g]).sum())} 名，和问题共有的词：{shared}")
        print(f"  排第 1 的是 {names[int(np.argmax(scores))]}")
