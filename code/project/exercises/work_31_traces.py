"""第九章第五节练习 1 参考答案：读追踪文件，看每次回答走了哪几步、慢在哪一步。

main.py service 每回答一次，就往 data/project/cache/traces.jsonl 追加一行。这里逐行读出来，
列出每次回答的结果、总用时、最慢的一步和走过的步骤。只读文件，不调用模型。
运行（在 code/project/ 目录下）：uv run python exercises/work_31_traces.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402

if __name__ == "__main__":
    if not config.TRACES.exists():
        sys.exit('还没有追踪记录，先运行 uv run python main.py service "……"')
    for line in config.TRACES.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        slowest = max(r["spans"], key=lambda s: s["ms"])
        print(f"{r['time']}｜{r['question'][:16]}｜{r['outcome']}｜共 {r['total_ms']:.0f} 毫秒，"
              f"最慢的是{slowest['name']}（{slowest['ms']:.0f} 毫秒）\n  " + " → ".join(s["name"] for s in r["spans"]))
