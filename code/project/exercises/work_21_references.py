"""第八章第二节练习 1 参考答案：用文件内部的条文引用，从另一个角度检查解析结果。

“本法第三十九条”“本条例第十七条、第十八条”这样的引用，指向同一份文件里的条。解析时丢了一条，或者把一条吞进了上一条，
指向它的引用就会落空。只统计带“本法、本条例、本规定、本办法、本解释”的写法；“依照劳动合同法第八十二条”这种跨文件引用不算。
运行（在 code/project/ 目录下，读仓库里的 laws.jsonl）：uv run python exercises/work_21_references.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import data_preparation as dp  # noqa: E402

CN = dp.CN
# “本法”后面可以连着几个条号：本法第三十九条和第四十条第一项、第二项
REF = re.compile(rf"本(?:法|条例|规定|办法|解释)((?:第[{CN}]+条(?:第[{CN}]+款)?(?:第[{CN}]+项)?[、和或及至]?)+)")

if __name__ == "__main__":
    records = [json.loads(line) for line in config.LAWS.read_text(encoding="utf-8").splitlines()]
    ids = {r["id"] for r in records}
    cited, missing = Counter(), []
    for r in records:
        for m in REF.finditer(r["text"]):
            for number in re.findall(rf"第([{CN}]+)条", m.group(1)):
                target = f"{r['short']}第{number}条"
                cited[target] += 1
                if target not in ids:
                    missing.append(f"{r['id']}：{m.group(0)}")
    print(f"文件内引用 {sum(cited.values())} 处，指向 {len(cited)} 条；找不到目标的 {len(missing)} 处"
          + ("：" + "；".join(missing) if missing else ""))
    print("被引用最多的 5 条：" + "；".join(f"{target} {n} 次" for target, n in cited.most_common(5)))
