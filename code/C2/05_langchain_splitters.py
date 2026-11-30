"""第二章第二节示例：LangChain 的切分器——默认参数用在中文法条上会出哪些问题，怎样改。

运行（在项目根目录）：uv run python code/C2/05_langchain_splitters.py
"""

import logging
from importlib import import_module

from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter

why = import_module("05_why_chunk")
CHINESE_SEPARATORS = ["\n\n", "\n", "。", "；", "，", "、", " ", ""]
PUNCTUATION = "。；，：、"


class Collector(logging.Handler):
    """把切分器打出的告警收集起来，方便打印到标准输出。"""

    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def overlap_length(a, b):
    """a 的结尾和 b 的开头相同的最长部分有多少个字。"""
    return next((k for k in range(min(len(a), len(b)), 0, -1) if a.endswith(b[:k])), 0)


def mid_sentence_cuts(text, chunks):
    """找出从字与字之间切开的位置：切口两边在原文里紧挨着，而且两边都不是标点。

    “紧挨着”的判断：取前一块的最后 8 个字和后一块的前 8 个字拼起来，如果原文里有这 16 个字，
    说明切口处没有被删掉的换行或空格。16 个字连在一起，在原文别处偶然重复的可能很小。
    """
    return [(a, b) for a, b in zip(chunks, chunks[1:])
            if a[-8:] + b[:8] in text and a[-1] not in PUNCTUATION and b[0] not in PUNCTUATION]


if __name__ == "__main__":
    law = why.read_law("labor_law.txt")
    collector = Collector()
    logging.getLogger("langchain_text_splitters").addHandler(collector)

    print("== 1. CharacterTextSplitter：按换行切开，再把小段合并到 100 字以内 ==")
    chunks = CharacterTextSplitter(separator="\n", chunk_size=100, chunk_overlap=0).split_text(law)
    print(f"{len(chunks)} 块；超过 100 字的 {sum(len(c) > 100 for c in chunks)} 块，最长 {max(map(len, chunks))} 字")
    print(f"切分器记录的告警 {len(collector.messages)} 条，例如：{collector.messages[0]}")

    print("\n== 2. RecursiveCharacterTextSplitter，默认分隔符 ==")
    chunks = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=0).split_text(law)
    cuts = mid_sentence_cuts(law, chunks)
    print(f"{len(chunks)} 块；从字与字之间切开的 {len(cuts)} 处，例如：")
    for a, b in cuts[1:3]:
        print(f"  …{a[-14:]}‖{b[:12]}…")

    print("\n== 3. 换成中文分隔符：keep_separator 取默认值与取 \"end\" ==")
    for keep in [True, "end"]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=0, separators=CHINESE_SEPARATORS, keep_separator=keep
        )
        chunks = splitter.split_text(law)
        starts = [c for c in chunks if c[0] in PUNCTUATION]
        print(f"keep_separator={keep!r}：{len(chunks)} 块，从字与字之间切开的 {len(mid_sentence_cuts(law, chunks))} 处，"
              f"以标点开头的 {len(starts)} 块：{[c[:10] for c in starts[:3]]}")

    print("\n== 4. chunk_overlap 是上限，不是保证 ==")
    for overlap in [30, 50]:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=100, chunk_overlap=overlap, separators=CHINESE_SEPARATORS, keep_separator="end"
        )
        chunks = splitter.split_text(law)
        lengths = [overlap_length(a, b) for a, b in zip(chunks, chunks[1:])]
        print(f"chunk_overlap={overlap}：{len(chunks)} 块；相邻的 {len(lengths)} 对里，完全没有重叠的 {lengths.count(0)} 对，"
              f"平均重叠 {sum(lengths) / len(lengths):.1f} 字，最多 {max(lengths)} 字")
