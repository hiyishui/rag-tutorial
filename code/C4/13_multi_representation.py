"""第四章第五节示例：多表示索引——为每条条文另外生成“可能被问到的问题”，和条文一起建索引，检索到后返回原条文。

生成的问题保存在 data/C4/article_questions.json；文件不存在时调用生成模型重新生成（141 次调用，约 3 分钟）。
比较几种用法：只用生成的问题；原文和生成的问题放进同一个索引；生成的问题单独作为第三路参与 RRF 融合。
运行（在项目根目录）：uv run python code/C4/13_multi_representation.py
"""

import json
import time
from importlib import import_module

cc = import_module("13_contextual_chunks")
qt, lexical = cc.qt, cc.lexical
QUESTIONS_FILE = lexical.ROOT / "data" / "C4" / "article_questions.json"
GENERATE = ("下面是一条劳动法律法规的条文。请写出 3 个普通劳动者可能会问、并且能用这条条文回答的问题，"
            "用日常口语，每行一个，不要编号，不要输出其他内容。\n\n《{law}》{text}")


def load_or_generate(chunks):
    """返回 {“《法规名》第X条”: [问题, …]}；没有缓存文件时逐条生成并保存。"""
    if QUESTIONS_FILE.exists():
        return json.loads(QUESTIONS_FILE.read_text(encoding="utf-8"))
    start = time.perf_counter()
    generated = {name: qt.lines(qt.chat(GENERATE.format(law=c.metadata["title"], text=c.page_content)))
                 for name, c in zip(lexical.names_of(chunks), chunks)}
    QUESTIONS_FILE.write_text(json.dumps(generated, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"生成了 {len(generated)} 条条文的问题，用时 {time.perf_counter() - start:.0f} s")
    return generated


if __name__ == "__main__":
    reranker = cc.cross.load_reranker()
    chunks, questions, golds = cc.load_eval()
    names, texts = lexical.names_of(chunks), [c.page_content for c in chunks]
    generated = load_or_generate(chunks)
    print("== 1. 生成的问题（举两例）==")
    for name in ["《中华人民共和国劳动法》第四十四条", "《中华人民共和国劳动法》第五十条"]:
        print(f"{name}：{' / '.join(generated[name])}")

    n, owners = len(chunks), list(range(len(chunks)))
    gen_texts = [q for name in names for q in generated[name]]
    gen_owners = [i for i, name in enumerate(names) for _ in generated[name]]
    plain, gen = cc.Index(texts, owners, n), cc.Index(gen_texts, gen_owners, n)
    contextual = [cc.with_context(c) for c in chunks]
    ctx = cc.Index(contextual, owners, n)
    print(f"\n== 2. 几种用法比较（共 {len(gen_texts)} 个生成的问题；每组三个数：第 1 名命中数 / 前 3 名命中数 / MRR）==")
    cc.report("原文", cc.evaluate(reranker, questions, golds, plain, texts))
    cc.report("只用生成的问题", cc.evaluate(reranker, questions, golds, gen, texts))
    cc.report("原文和生成的问题放进同一个索引", cc.evaluate(reranker, questions, golds, cc.Index(texts + gen_texts, owners + gen_owners, n), texts))
    cc.report("生成的问题作为第三路", cc.evaluate(reranker, questions, golds, plain, texts, extra=gen))
    cc.report("上下文增强", cc.evaluate(reranker, questions, golds, ctx, contextual))
    cc.report("上下文增强，生成的问题作为第三路", cc.evaluate(reranker, questions, golds, ctx, contextual, extra=gen))

    print("\n== 3. 只用生成的问题时，正确条文掉出前 3 名的题：谁排在了前面 ==")
    query_vectors = cc.basics.normalize(cc.basics.embed(questions))
    for q, (question, g, qv) in enumerate(zip(questions, golds, query_vectors)):
        scores = gen.vectors @ qv
        ranked = cc.fusion.top(gen.by_article(scores), n)
        if ranked.index(g) >= 3:  # 下标从 0 开始，>= 3 表示排在前 3 名之外
            best = lambda article: max((float(scores[k]), gen_texts[k]) for k in range(len(gen_texts)) if gen_owners[k] == article)  # noqa: E731
            top_score, top_text = best(ranked[0])
            gold_score, gold_text = best(g)
            print(f"{question}（正确条文第 {ranked.index(g) + 1} 名）\n  第 1 名 {names[ranked[0]]}，靠的是“{top_text}” {top_score:.3f}"
                  f"\n  正确条文 {names[g]} 最像的是“{gold_text}” {gold_score:.3f}")
