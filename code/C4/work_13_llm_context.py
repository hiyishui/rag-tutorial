"""第四章第五节练习 3 参考答案：让大模型为每条条文写一句上下文，加在法规名和章名后面。

这是 Anthropic “上下文检索”（Contextual Retrieval）的简化版：原方法把整部文档交给模型，这里只给法规名、章名和这一条，
让模型用一句话说明这一条规定的是什么。要调用生成模型 141 次，约 3 分钟。
运行（在项目根目录）：uv run python code/C4/work_13_llm_context.py
"""

from importlib import import_module

cc = import_module("13_contextual_chunks")
qt = cc.qt
PROMPT = ("下面是《{law}》{chapter}中的一条。请用一句话说明这一条规定的是什么事、适用于什么人，"
          "便于检索时找到它。只输出这句话。\n\n{text}")

if __name__ == "__main__":
    reranker = cc.cross.load_reranker()
    chunks, questions, golds = cc.load_eval()
    owners, names = list(range(len(chunks))), cc.lexical.names_of(chunks)
    sentences = [qt.chat(PROMPT.format(law=c.metadata["title"], chapter=c.metadata["chapter"] or "", text=c.page_content)) for c in chunks]
    for name in ["《中华人民共和国劳动法》第五十条", "《超龄劳动者基本权益保障暂行规定》第十二条"]:
        print(f"{name}：{sentences[names.index(name)]}")
    metadata_only = [cc.with_context(c) for c in chunks]
    with_sentence = [cc.with_context(c).replace("\n", f"\n{s}\n", 1) for c, s in zip(chunks, sentences)]
    for label, texts in [("法规名和章名", metadata_only), ("法规名和章名 + 模型写的一句话", with_sentence)]:
        cc.report(label, cc.evaluate(reranker, questions, golds, cc.Index(texts, owners, len(chunks)), texts))
