"""计算工具：按法条的规则，由程序计算（第九章第三节）。模型只负责从问题里读出数字，算数和套规则交给这里。

  compensation：经济补偿和违法解除的赔偿金，《中华人民共和国劳动合同法》第四十七条、第八十七条；
  annual_leave_pay：应休未休年休假的工资报酬，《企业职工带薪年休假实施办法》第十条；
  retirement：延迟以后的法定退休年龄和退休时间，《国务院关于渐进式延迟法定退休年龄的办法》第一条和所附的对照表。
每个函数返回（说明，依据的条文）：说明写清用了哪条规定、怎么算、结果是多少，交给生成模型采用；
依据的条文是语料里的记录 id，放进资料，模型才能引用原文。
"""

# 原法定退休年龄 → （人员类别，每几个月延迟一个月，最多延迟几个月），延迟退休办法第一条
RETIREMENT = {60: ("男职工", 4, 36), 55: ("原法定退休年龄五十五周岁的女职工", 4, 36),
              50: ("原法定退休年龄五十周岁的女职工", 2, 60)}
START = 2025 * 12  # 2025 年 1 月。月份记成“年 × 12 + 月 − 1”，两个月份相减就是相差几个月


def money(x):
    """金额写成“36 万元”或“1200 元”。"""
    return f"{x / 10000:g} 万元" if x >= 10000 and x % 1000 == 0 else f"{x:g} 元"


def compensation(months_worked, monthly_wage=None, local_average=None, illegal=False):
    """经济补偿：每满一年支付一个月工资；剩下的六个月以上按一年算，不满六个月的支付半个月工资（第四十七条第一款）。
    月工资高于当地上年度职工月平均工资三倍的，按三倍计算，年限最多十二年（第二款）。违法解除的，赔偿金是它的二倍（第八十七条）。"""
    years, rest = divmod(months_worked, 12)
    months = years + (1 if rest >= 6 else 0.5 if rest else 0)  # 法律上的“以上”包括本数，满六个月算一年
    left = (f"，剩下的 {rest} 个月在六个月以上，按一年算" if rest >= 6 else f"，剩下的 {rest} 个月不满六个月，支付半个月工资" if rest else "")
    lines = [f"按《中华人民共和国劳动合同法》第四十七条：工作 {years} 年" + (f" {rest} 个月" if rest else "")
             + f"，每满一年支付一个月工资{left}，共 {months:g} 个月工资。"]
    base = monthly_wage
    if monthly_wage and local_average and monthly_wage > 3 * local_average:
        base, months = 3 * local_average, min(months, 12)
        lines.append(f"月工资 {money(monthly_wage)}，高于当地上年度职工月平均工资 {money(local_average)}的三倍，"
                     f"按三倍即 {money(base)}计算，年限最多算十二年，所以按 {months:g} 个月算。")
    amount = base * months if base else None
    if amount:
        lines.append(f"经济补偿：{money(base)} × {months:g} = {money(amount)}。")
    if illegal:
        lines.append("违法解除劳动合同的，按第八十七条支付经济补偿标准的二倍作为赔偿金："
                     + (f"{money(amount)} × 2 = {money(amount * 2)}。" if amount else f"{months:g} × 2 = {months * 2:g} 个月工资。"))
    return "".join(lines), ["劳动合同法第四十七条"] + (["劳动合同法第八十七条"] if illegal else [])


def annual_leave_pay(daily_wage, days):
    """应休未休的年休假：按日工资收入的 300% 支付，其中包含正常工作期间的工资收入（实施办法第十条），所以额外支付的是 200%。"""
    extra = daily_wage * days * 2
    return (f"按《企业职工带薪年休假实施办法》第十条：未休的年休假按日工资收入的 300% 支付，其中包含正常工作期间的工资收入，"
            f"所以单位额外支付的是 200%：{money(daily_wage)} × {days} 天 × 200% = {money(extra)}。"), ["年休假实施办法第十条"]


def delayed(birth_year, birth_month, original_age):
    """返回（延迟几个月，改革后的法定退休年龄折合几个月，改革后退休的月份）。从 2025 年 1 月起，原退休时间每晚四个月
    （原五十周岁的女职工是每晚两个月），延迟的月数多一个月，直到上限；原退休时间在 2025 年 1 月以前的，不延迟。"""
    _, step, cap = RETIREMENT[original_age]
    original = birth_year * 12 + birth_month - 1 + original_age * 12
    delay = 0 if original < START else min(cap, (original - START) // step + 1)
    return delay, original_age * 12 + delay, original + delay


def ym(month):
    """月份 → “2031 年 10 月”。"""
    return f"{month // 12} 年 {month % 12 + 1} 月"


def age_text(months):
    """年龄的月数 → “61 岁 5 个月”。"""
    return f"{months // 12} 岁" + (f" {months % 12} 个月" if months % 12 else "")


def retirement(birth_year, birth_month, original_age):
    """延迟以后的法定退休年龄和退休时间。original_age 是原法定退休年龄：男职工 60，女职工 50 或 55。"""
    category, step, cap = RETIREMENT[original_age]
    delay, new_age, retire = delayed(birth_year, birth_month, original_age)
    original = retire - delay
    text = (f"按《国务院关于渐进式延迟法定退休年龄的办法》第一条和所附对照表（{category}）：{birth_year} 年 {birth_month} 月出生，"
            f"原法定退休年龄 {original_age} 周岁，原退休时间 {ym(original)}。")
    if not delay:
        text += "原退休时间在 2025 年 1 月以前，不延迟。"
    else:
        late = original - START
        text += (f"从 2025 年 1 月起，原退休时间每晚 {step} 个月，多延迟 1 个月（原定 2025 年 1 月至 {step} 月退休的延迟 1 个月），"
                 f"最多延迟 {cap} 个月。原退休时间比 2025 年 1 月晚 {late} 个月，{late} ÷ {step} = {late // step}（余数舍去），"
                 f"延迟 {late // step} + 1 = {late // step + 1} 个月" + (f"，超过上限，按 {cap} 个月算。" if late // step + 1 > cap else "。"))
    return text + f"法定退休年龄 {age_text(new_age)}，{ym(retire)}退休。", ["延迟退休办法第一条"]
