"""第八章第三节练习 3 参考答案：模拟一次法规更新，看增量同步改了哪些记录、算了几次向量。

在索引的一个副本上操作（建在系统的临时文件夹里，结束时自动删除），不动 data/project/laws.db。第一次同步时做三处模拟的改动：
劳动法第四十四条的文字末尾加上“（测试）”；去掉放假办法的全部记录；劳动法第一条只改 source（不写进索引的字段）。
第二次同步时恢复原样。要先运行过 main.py build-index。
运行（在 code/project/ 目录下）：uv run python exercises/work_22_incremental.py
"""

import copy
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # 让脚本能导入 code/project/ 下的模块
import config  # noqa: E402
from modules import index_construction as ic  # noqa: E402


def report(title, stats):
    kinds = (("added", "新增"), ("updated", "修改"), ("removed", "删除"))
    counts = "，".join(f"{name} {len(stats[key])} 条" for key, name in kinds)
    print(f"{title}：{counts}；算向量 {len(stats['added']) + len(stats['updated'])} 条，用时 {stats['embed_s']:.1f} 秒")
    for key, name in kinds:
        if stats[key]:
            print(f"  {name}：{'、'.join(stats[key])}")


if __name__ == "__main__":
    records = ic.load_records()
    folder = tempfile.TemporaryDirectory()  # 运行结束或中途出错，都会自动删除
    shutil.copytree(config.INDEX_DB, Path(folder.name) / "laws.db")  # Milvus Lite 的数据库是一个文件夹，整个复制
    client = ic.open_client(Path(folder.name) / "laws.db")

    changed = [copy.deepcopy(r) for r in records if r["short"] != "放假办法"]
    for r in changed:
        if r["id"] == "劳动法第四十四条":
            r["text"] += "（测试）"
        if r["id"] == "劳动法第一条":
            r["source"] = "https://example.com/"
    report("第一次同步（三处改动）", ic.sync(client, changed))
    report("第二次同步（恢复原样）", ic.sync(client, records))
    failed = ic.self_check(client, records)
    n = len(records)
    print(f"恢复后自查：向量 {n - len(failed['dense'])}/{n}，BM25 {n - len(failed['sparse'])}/{n}")
    client.close()
    ic.release(Path(folder.name) / "laws.db")
    folder.cleanup()
