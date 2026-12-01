"""第六章第一节示例：评估指标——检索指标、关键点匹配和配对 bootstrap。

本文件定义本节共用的指标函数，供其他脚本复用。直接运行时，用几个能手算的小例子演示每个指标怎么算。
运行（在项目根目录）：uv run python code/C6/16_metrics.py
"""

import re

import numpy as np

K = 3  # 交给生成模型的资料条数，和第五章一致
CN_DIGITS = {"零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000}
CN_NUMBER = re.compile("[零一二两三四五六七八九十百千]+")


def chinese_number(text):
    """中文数字转整数，如“三十六”→ 36、“一百五十”→ 150。做法同第二章第二节 05_split_by_article.py 的 chinese_number，多支持了“两”和“千”。"""
    total, digit = 0, 0
    for ch in text:
        if ch in CN_DIGITS:
            digit = CN_DIGITS[ch]
        else:
            total += (digit or 1) * CN_UNITS[ch]
            digit = 0
    return total + digit


def normalize(text):
    """统一写法再比较：“百分之N”换成“N%”，其余中文数字换成阿拉伯数字，去掉空白。"""
    text = text.replace("％", "%")
    text = re.sub(r"百分之(\d+|[零一二两三四五六七八九十百千]+)",
                  lambda m: f"{m.group(1) if m.group(1).isdigit() else chinese_number(m.group(1))}%", text)
    text = CN_NUMBER.sub(lambda m: str(chinese_number(m.group())), text)
    return re.sub(r"\s+", "", text)


def keypoint_hits(answer, keypoints):
    """每个关键点是否出现在回答里。一个关键点的几种等价写法用“|”分隔，出现任何一种就算命中。"""
    text = normalize(answer)
    return [any(normalize(alt) in text for alt in point.split("|")) for point in keypoints]


def ranks_of(order, gold):
    """每条正确条文在检索结果中排第几（从 1 开始）；不在结果里的记为 None。"""
    return [order.index(g) + 1 if g in order else None for g in gold]


def hit_at(ranks, k=K):
    """Hit@k：前 k 名里有没有正确条文，有记 1，没有记 0。"""
    return float(any(r is not None and r <= k for r in ranks))


def recall_at(ranks, k=K):
    """Recall@k：正确条文中，进了前 k 名的比例。"""
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def reciprocal_rank(ranks):
    """倒数排名：排得最靠前的那条正确条文，名次的倒数；一条都没找到记 0。对所有题取平均就是 MRR。"""
    found = [r for r in ranks if r is not None]
    return 1 / min(found) if found else 0.0


def paired_bootstrap(before, after, n=10000, size=None, seed=0):
    """配对 bootstrap：有放回地重抽题目，两种做法用同一批抽到的题，算平均分之差（after − before）。

    每次抽 size 道题（默认和原来的题数一样），重复 n 次。
    返回（实际的平均差，n 个平均差中第 2.5 和第 97.5 个百分位数，即 95% 置信区间）。
    """
    before, after = np.asarray(before, float), np.asarray(after, float)
    size = len(before) if size is None else size
    picks = np.random.default_rng(seed).integers(0, len(before), size=(n, size))  # n 行，每行是一次重抽到的题号
    diffs = (after[picks] - before[picks]).mean(axis=1)
    return float((after - before).mean()), *np.percentile(diffs, [2.5, 97.5])


if __name__ == "__main__":
    print("== 1. 检索指标：一道题有两条正确条文，分别排第 2 名和第 5 名 ==")
    ranks = ranks_of(["甲", "乙", "丙", "丁", "戊"], ["乙", "戊"])
    print(f"名次 {ranks}：Hit@1 = {hit_at(ranks, 1):.0f}，Hit@3 = {hit_at(ranks):.0f}，"
          f"Recall@3 = {recall_at(ranks):.2f}，Recall@5 = {recall_at(ranks, 5):.2f}，倒数排名 = {reciprocal_rank(ranks):.2f}")
    many = [[1], [2], [None], [3, None]]
    print(f"4 道题的名次 {many}：MRR = ({' + '.join(f'{reciprocal_rank(r):.3g}' for r in many)}) / 4 = "
          f"{np.mean([reciprocal_rank(r) for r in many]):.3f}")

    print("\n== 2. 统一写法 ==")
    for text in ["支付不低于工资的百分之三百的工资报酬", "试用期最长 6 个月", "提前三十日", "第四十四条", "按照日工资收入的300%"]:
        print(f"{text} → {normalize(text)}")

    print("\n== 3. 关键点匹配 ==")
    points = ["三十日|三十天", "书面"]
    for answer in ["应当提前30天书面通知你。", "需要提前一个月通知。", "应当提前三十日以书面形式通知劳动者本人 [1]。"]:
        print(f"{answer} → {keypoint_hits(answer, points)}")

    print("\n== 4. 配对 bootstrap：5 道题，改进前后的得分 ==")
    before, after = [1, 0.5, 1, 0, 1], [1, 1, 1, 0.5, 1]
    diff, lo, hi = paired_bootstrap(before, after)
    print(f"改进前 {before}，改进后 {after}\n平均差 {diff:+.2f}，95% 置信区间 [{lo:+.2f}, {hi:+.2f}]")
