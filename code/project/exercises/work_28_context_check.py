"""第九章第二节练习 1 参考答案：模型写的说明靠得住吗？用程序核对两种能核对的内容。

  章：说明里写了“第X章”的，和这一条实际所在的章比较；
  条号：说明里提到、原文里却没有的条号（不算这一条自己），多半是模型补出来的，不一定对。
只读 data/project/contexts.jsonl，不调用模型，几秒钟。
运行（在 code/project/ 目录下）：uv run python exercises/work_28_context_check.py
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
from modules import data_preparation as dp  # noqa: E402
from modules import index_construction as ic  # noqa: E402
from modules import index_enhancement as ie  # noqa: E402

CHAPTER = re.compile(rf"第([{dp.CN}]+)章")
NUMBER = re.compile(rf"第([{dp.CN}]+|\d+)条")

if __name__ == "__main__":
    records = {r["id"]: r for r in ic.load_records()}
    contexts = ie.load_contexts()
    chaptered = [r for r in records.values() if r["chapter"] and CHAPTER.match(r["chapter"])]
    said = [(r, CHAPTER.findall(contexts[r["id"]])) for r in chaptered]
    said = [(r, found) for r, found in said if found]
    wrong = [(r, found) for r, found in said if CHAPTER.match(r["chapter"]).group(1) not in found]
    print(f"== 1. 章：分章的法规有 {len(chaptered)} 条，说明里写了第几章的 {len(said)} 条，其中没写对所在章的 {len(wrong)} 条 ==")
    for r, found in wrong[:3]:
        print(f"[{r['id']}] 实际在“{r['chapter']}”；说明：{contexts[r['id']]}")

    extra = {}
    for r in records.values():
        own = set(NUMBER.findall(r["text"])) | {r["label"][1:-1]}
        extra[r["id"]] = sorted(set(NUMBER.findall(contexts[r["id"]])) - own)
    citing = [r for r in records.values() if set(NUMBER.findall(r["text"])) - {r["label"][1:-1]}]
    print(f"\n== 2. 条号：{sum(bool(v) for v in extra.values())} 条说明提到了原文没有的条号；原文引用了别的条文的有 {len(citing)} 条 ==")
    for i in ("劳动合同法第四十条", "劳动合同法第四十七条", "劳动法第三十五条"):
        print(f"[{i}] 原文没有：{'、'.join(f'第{n}条' for n in extra[i]) or '无'}；说明：{contexts[i]}")
