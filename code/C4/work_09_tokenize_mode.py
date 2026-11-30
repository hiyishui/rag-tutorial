"""第四章第一节练习 1 参考答案：jieba 的精确模式和搜索模式，哪个让 BM25 和混合检索更准？

精确模式（jieba.cut）把一句话切成不重叠的词；搜索模式（jieba.cut_for_search）在此基础上把长词里的短词也切出来。
运行（在项目根目录）：uv run python code/C4/work_09_tokenize_mode.py
"""

from importlib import import_module

fusion = import_module("09_fusion")
lexical, dist = fusion.lexical, fusion.dist


def exact_tokenize(text):
    """精确模式，其余处理（去空白、转小写）和 09_bm25.py 的 tokenize 相同。"""
    return [t.strip().lower() for t in lexical.jieba.cut(text) if t.strip()]


if __name__ == "__main__":
    chunks, items, gold = dist.load_corpus()
    questions, golds = fusion.load_questions(chunks, items, gold)
    dense = dist.similarity_matrix(questions, chunks)
    for text in ["第七十九条讲的是什么？", "公司可以用购物卡代替工资发放吗？"]:
        print(f"精确模式：{' / '.join(exact_tokenize(text))}")
        print(f"搜索模式：{' / '.join(lexical.tokenize(text))}")

    print("\n分词方式  方法    第 1 名命中数 / 前 3 名命中数 / MRR（全部 24 题）")
    for label, tokenizer in [("搜索模式", lexical.tokenize), ("精确模式", exact_tokenize)]:
        bm25 = lexical.BM25([c.page_content for c in chunks], tokenizer)
        lex_ranks, rrf_ranks = [], []
        for q, (question, g) in enumerate(zip(questions, golds)):
            lex = bm25.scores(question)
            lex_ranks.append(fusion.rank_in(fusion.top(lex, len(chunks)), g))
            rrf_ranks.append(fusion.rank_in(fusion.rrf([fusion.top(lex), fusion.top(dense[q])])[0], g))
        print(f"{label}  BM25  {fusion.summary(lex_ranks):>24}")
        print(f"{label}  RRF   {fusion.summary(rrf_ranks):>24}")
        print(f"          BM25 逐题名次：{lex_ranks}")
