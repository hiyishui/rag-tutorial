"""生成模块：问题 + 检索到的条文 → 带法条引用的回答（第八章第五节）。

沿用第五章第一节的做法：资料编号，模型用 [1]、[2] 标出依据，程序核对编号、再换成法规名和条号给用户看；
资料完全不能回答时，模型只回答固定的拒答语。两种情况不调用模型，由程序直接回答：
条号直达却没有这一条；问题只写了条号、没写法规名，分不清是哪一部。条号直达、模型却拒答时，由程序附上那一条的原文。
"""

import re

from modules import llm
from modules import retrieval as rt

REFUSAL = "资料中没有找到依据"
SYSTEM = ("你是劳动法问答助手，只能依据<资料>中编了号的法条回答。要求：\n"
          "1. 每句话末尾用方括号标出依据的资料编号，如 [1] 或 [1][2]；\n"
          "2. 只写资料里有的内容，不要补充你自己知道的其他法律规定；\n"
          "3. 资料只能回答问题的一部分时，只回答这一部分，并说明其余部分资料中没有依据；\n"
          f"4. 资料完全不能回答问题时，只回答“{REFUSAL}”；\n"
          "5. 标着“（已废止）”的款已经失效，不能作为依据；问题里的说法如果出自已废止的款，要指出它已经废止；\n"
          "6. 注意每条资料的适用对象，比如只适用于超龄劳动者的条文，不能用来回答一般劳动者的问题；\n"
          "7. 需要计算的，写出计算过程。")
CITATION = re.compile(r"\[(\d+)\]")
MAX_TOKENS = 2048  # 回答最多 2048 个 token：正常的回答不到 300 个；模型偶尔陷入重复、一直写下去时，靠它停下来（第八章第六节）
BUDGET = 3000  # 资料最多 3000 字：按 Ollama 默认的 4096 个 token 上下文、约 1.6 字 1 个 token 估算，给提示词的其余部分和回答留出余量


def cite_name(record):
    """给用户看的出处：《法规全称》第X条；附录、附件写成“附录一”；整篇的决定只写法规名。"""
    return f"《{record['law']}》{record['label']}"


def header(record):
    """资料里每条的第一行：出处、效力级别、施行日期，分章节的再加章、节；有废止的款时写明。"""
    where = "".join(f" {x}" for x in (record["chapter"], record["section"]) if x)
    repealed = "".join(f"；第 {x['paragraph']} 款自 {x['date']} 起废止，依据{x['by']}" for x in record.get("repealed", []))
    return f"《{record['law']}》{where}（{record['level']}，{record['effective']} 起施行{repealed}）"


def build_context(records, budget=BUDGET):
    """按检索的先后给资料编号，字数超出预算的不再加入。返回（资料文字，用上的记录）。"""
    parts, used, size = [], [], 0
    for record in records:
        part = f"[{len(used) + 1}] {header(record)}\n{record['text']}"
        if used and size + len(part) > budget:
            break
        parts.append(part)
        used.append(record)
        size += len(part)
    return "\n\n".join(parts), used


def messages(question, context, system=SYSTEM):
    return [{"role": "system", "content": system}, {"role": "user", "content": f"<资料>\n{context}\n</资料>\n\n问题：{question}"}]


def generate(question, context, system=SYSTEM, stream=False):
    """调用生成模型。stream=False 时返回（回答，用量）；stream=True 时返回一个逐段产出文字的生成器。"""
    resp = llm.client.chat.completions.create(model=llm.config.MODEL_NAME, messages=messages(question, context, system),
                                              temperature=0, seed=llm.config.SEED, max_tokens=MAX_TOKENS, stream=stream,
                                              **llm.EXTRA)
    if stream:
        return (chunk.choices[0].delta.content or "" for chunk in resp if chunk.choices)
    return resp.choices[0].message.content.strip(), resp.usage


def check(answer, used):
    """核对引用：返回（引用了哪些编号，超出资料范围的编号，是否拒答）。

    拒答按第五章的标准判断：含拒答语、又没有引用任何资料。不能要求和拒答语一字不差，模型常在末尾加个句号。
    """
    cited = list(dict.fromkeys(int(n) for n in CITATION.findall(answer)))
    return cited, [n for n in cited if not 1 <= n <= len(used)], REFUSAL in answer and not cited


def render(answer, used):
    """把 [n] 换成 【《法规名》第X条】给用户看；超出范围的编号原样保留，方便发现问题。"""
    return CITATION.sub(lambda m: f"【{cite_name(used[int(m.group(1)) - 1])}】" if 1 <= int(m.group(1)) <= len(used)
                        else m.group(0), answer)


def direct_reply(question, retrieval, records):
    """不必调用模型就能回答的两种情况，返回回答；其余情况返回 None。records 是全部记录 {id: 记录}。"""
    laws, numbers = rt.parse(question)
    labels = "、".join(f"第{chinese_number(n)}条" for n in numbers)
    if retrieval["route"] == "条号直达" and not retrieval["hits"]:
        own = [r for r in records.values() if r["short"] == laws[0]]
        return f"《{own[0]['law']}》共 {max(r['number'] or 0 for r in own)} 条，没有{labels}。"
    if numbers and not laws:
        having = list(dict.fromkeys(r["law"] for r in records.values() if r["number"] in numbers))
        return f"有 {len(having)} 部法规都有{labels}，请说明是哪一部：" + "、".join(f"《{law}》" for law in having) + "。"
    return None


def lookup_note(retrieval, used, refused):
    """条号直达、模型却拒答时，多半是用户记错了条号：附上取出的条文原文，请用户核对。其余情况返回 None。"""
    if retrieval["route"] != "条号直达" or not refused:
        return None
    return "你问的条文原文如下，请核对条号是否记错：\n" + "\n".join(f"《{r['law']}》{r['text']}" for r in used)


def chinese_number(number):
    """整数 → 中文数字（条号最大到九百九十九），如 102 → 一百零二、14 → 十四。"""
    digits = "零一二三四五六七八九"
    hundreds, tens, ones = number // 100, number // 10 % 10, number % 10
    text = f"{digits[hundreds]}百" if hundreds else ""
    if tens:
        text += ("" if tens == 1 and not hundreds else digits[tens]) + "十"
    elif hundreds and ones:
        text += "零"
    return text + (digits[ones] if ones else "")
