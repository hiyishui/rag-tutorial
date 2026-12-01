"""第八章第六节实验：忠实度——回答里关于法律规定的说法，是否都能在资料里找到依据。

评判沿用第六章第一节校验过的做法：qwen3:8b 打开思考，先列出无依据的说法，再由程序下结论（列出了就算无依据）；
资料比第六章长，窗口调到 8192（evaluation.judge）。
评判两种回答：主方案的回答；闭卷的回答（拿主方案检索到的资料去查，看不检索时模型说的话有多少能在资料里找到）。
作者逐个读过主方案的 50 个回答，标注存在 data/project/faithfulness_labels.json，用来校验评判。
要先运行过 25_generation.py；评判结果缓存在 data/project/cache/25_judge_*.json，第一次运行约 20 分钟。
运行（在 code/project/ 目录下）：uv run python experiments/25_faithfulness.py
"""

import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402
from modules import evaluation as ev  # noqa: E402

LABELS = config.DATA / "faithfulness_labels.json"


def load(name):
    path = config.CACHE / f"{name}.json"
    if not path.exists():
        sys.exit(f"找不到 {path}，请先运行 uv run python experiments/25_generation.py")
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    items = ev.load_eval_set()
    main, closed = load("25_main"), load("25_closed")
    labels = {x["id"]: x for x in json.loads(LABELS.read_text(encoding="utf-8"))}
    judged = {"主方案": ev.cached("25_judge_main", items, lambda x: ev.judge(x["question"], main[x["id"] - 1]["context"],
                                                                            main[x["id"] - 1]["answer"])),
              "闭卷": ev.cached("25_judge_closed", items, lambda x: ev.judge(x["question"], main[x["id"] - 1]["context"],
                                                                          closed[x["id"] - 1]["answer"]))}
    tokens = [j["output_tokens"] for rows in judged.values() for j in rows]
    failed = sum(j["verdict"] == "评判失败" for rows in judged.values() for j in rows)
    print(f"== 1. 评判的输出（含思考）每次 {min(tokens)}–{max(tokens)} 个 token，上限 {ev.JUDGE_CTX // 2}（窗口 {ev.JUDGE_CTX}）；"
          f"写满上限、没给出结论的 {failed} 个（算作和作者不一致）==")

    print("\n== 2. 主方案：作者标注和评判对照（不含拿不准的回答）==")
    pairs = [(labels[x["id"]]["label"], j["verdict"]) for x, j in zip(items, judged["主方案"])]
    count = Counter(pairs)
    print(f"作者标注：有依据 {sum(a == '有依据' for a, _ in pairs)}，无依据 {sum(a == '无依据' for a, _ in pairs)}，"
          f"拿不准 {sum(a == '拿不准' for a, _ in pairs)}")
    print(dp.pad("", 16) + dp.pad("评判：有依据", 14, True) + dp.pad("评判：无依据", 14, True))
    for label in ("有依据", "无依据"):
        print(dp.pad("作者：" + label, 16) + f"{count[label, '有依据']:>14}{count[label, '无依据']:>14}")
    clear = [(a, v) for a, v in pairs if a != "拿不准"]
    agree = sum(a == v for a, v in clear)
    print(f"一致率 {agree}/{len(clear)} = {agree / len(clear):.1%}")

    print("\n== 3. 评判结论为有依据的比例 ==")
    for name, rows in judged.items():
        print(f"{dp.pad(name, 8)}{sum(j['verdict'] == '有依据' for j in rows)}/{len(rows)}")

    print("\n== 4. 评判和作者不一致、或作者标为无依据的主方案回答 ==")
    for x, j in zip(items, judged["主方案"]):
        label = labels[x["id"]]
        if label["label"] == "无依据" or (label["label"] != "拿不准" and label["label"] != j["verdict"]):
            print(f"第 {x['id']} 题 {x['question']}\n  作者：{label['label']}" + (f"，{label['note']}" if label["note"] else "")
                  + f"\n  评判：{j['verdict']}"
                  + (f"，列出 {'；'.join(j['unsupported'])}" if j["unsupported"] else ""))
