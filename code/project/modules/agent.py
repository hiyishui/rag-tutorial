"""Agentic RAG 工作流（第九章第三节）：在主流程前后加几步，用 LangGraph 搭建，同第七章第一节。
走哪几步由代码决定，模型只做两种判断：要不要计算、参数是多少（plan），资料够不够、还缺什么（check）。

  plan       模型先写一句问题要算什么，再选计算工具、读出参数，输出受 JSON Schema 约束；
  calculate  程序检查必填的参数，用 tools.py 计算；计算依据的条文放在资料最前面；
  retrieve   检索，取前 5 条，同主流程；第一次检索时，条号直达的两种情况由程序直接回答（第八章第五节）；
  expand     顺着这几条的引用补上被引用的条文；有款被废止的，补上废止它的新规定；
  check      模型判断资料够不够，不够时写一个补充检索的问题；最多检索 MAX_SEARCHES 次；
  generate   生成回答，同主流程；有计算结果时，作为 <计算> 一段附在问题后面。
"""

import json
import re
import time
from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from modules import generation as gen
from modules import llm
from modules import retrieval as rt
from modules import tools

K = 5  # 每次检索取前 5 条，同主流程
MAX_SEARCHES = 2  # 第一次用原问题检索；资料不够时，最多再补 1 次（第七章第一节）
NO_TOOL = "不用计算"
PARAMS = {"经济补偿": ["years", "months", "monthly_wage", "local_average", "illegal"],  # 工具 → 它的参数
          "年休假工资": ["daily_wage", "days"], "退休时间": ["birth_year", "birth_month", "original_age"]}
NEED = "先在 need 里用一句话写出问题要算的是什么（不用算的写“无”），再选 tool。"
PLAN = ("你是劳动法问答助手的调度员。判断回答下面的问题需不需要用计算工具，需要的话从问题里读出参数。工具有三个：\n"
        "经济补偿：劳动合同解除或者终止时，按在本单位的工作年限计算的经济补偿，或者违法解除的赔偿金（经济补偿的二倍）；"
        "未签书面劳动合同的二倍工资、加班费、试用期等都不是这一项。参数：years 在本单位工作的整年数（必填），"
        "months 不满一年的月数，monthly_wage 月工资（元），local_average 当地上年度职工月平均工资（元），illegal 是否违法解除；\n"
        "年休假工资：应休未休的年休假，单位要额外支付多少钱。参数：daily_wage 日工资（元，必填），days 未休的天数（必填）；\n"
        "退休时间：按出生年月，算一个人延迟退休以后的法定退休年龄、退休时间或者延迟了几个月，问“我几岁退休”“哪年退休”都用它。"
        "参数：birth_year 出生年份、birth_month 出生月份、"
        "original_age 原法定退休年龄（都必填）：男职工是 60，女职工是 50 或 55，问题里没说是哪一种的填 null。\n"
        f"{NEED}问题不是这三种计算，或者缺少必填的参数，tool 填“{NO_TOOL}”。问题里没有提到的参数填 null，不要猜。\n\n"
        "问题：{question}")
NUMBER, INTEGER = {"type": ["number", "null"]}, {"type": ["integer", "null"]}
PLAN_SCHEMA = {"type": "object", "properties": {
    "need": {"type": "string"}, "tool": {"type": "string", "enum": [*PARAMS, NO_TOOL]},
    "years": INTEGER, "months": INTEGER, "monthly_wage": NUMBER, "local_average": NUMBER, "illegal": {"type": "boolean"},
    "daily_wage": NUMBER, "days": INTEGER, "birth_year": INTEGER, "birth_month": INTEGER,
    "original_age": {"type": ["integer", "null"], "enum": [*tools.RETIREMENT, None]}}, "additionalProperties": False}
PLAN_SCHEMA["required"] = list(PLAN_SCHEMA["properties"])  # 每个字段都要写，没有的填 null；字段按这里的顺序生成
CHECK = ("判断下面的资料能不能回答问题的每一部分。\n"
         "能回答，enough 为 true，query 为空字符串；有一部分在资料里完全没有涉及，enough 为 false，"
         "并在 query 里写一个检索问题，只问缺的那一部分。\n\n<资料>\n{context}\n</资料>\n\n问题：{question}")
CHECK_SCHEMA = {"type": "object", "properties": {"enough": {"type": "boolean"}, "query": {"type": "string"}},
                "required": ["enough", "query"], "additionalProperties": False}
CALC = ("\n\n<计算>\n{calculation}\n</计算>\n<计算>里是程序按法条规则算出的结果。回答时照着它写出计算过程和结果，"
        "其中的年龄、日期、金额都以<计算>为准，不要自己重新计算，并标出它依据的资料编号。")

CN = rt.dp.CN
ARTICLES = rf"((?:第[{CN}]+条(?:第[{CN}]+款)?(?:第[{CN}]+项)?[、和或及至]?)+)"  # 一串条号：第三十九条和第四十条第一项、
NAMES = "|".join(re.escape(a) for a in sorted(rt.ALIASES, key=len, reverse=True))
REFERENCE = re.compile(rf"(?:《({NAMES})》|({NAMES})|本(?:法|条例|规定|办法|解释)){ARTICLES}")


def json_chat(prompt, name, schema):
    """调用一次模型，回答受 JSON Schema 约束，返回解析后的字典。"""
    return json.loads(llm.chat([{"role": "user", "content": prompt}],
                               response_format={"type": "json_schema", "json_schema": {"name": name, "schema": schema}}))


def call_tool(p):
    """按 plan 节点读出的工具和参数 p 计算，返回（说明，依据的条文）；没选工具或缺必填的参数时返回 None，不替模型补参数。"""
    if p["tool"] == "经济补偿" and p["years"] is not None:
        return tools.compensation(p["years"] * 12 + (p["months"] or 0), p["monthly_wage"], p["local_average"], p["illegal"])
    if p["tool"] == "年休假工资" and None not in (p["daily_wage"], p["days"]):
        return tools.annual_leave_pay(p["daily_wage"], p["days"])
    if p["tool"] == "退休时间" and None not in (p["birth_year"], p["birth_month"], p["original_age"]):
        return tools.retirement(p["birth_year"], p["birth_month"], p["original_age"])
    return None


def references(record, records):
    """这一条引用的、语料里存在的其他条文，按出现的先后（同第八章第四节练习 3）。"""
    ids = []
    for m in REFERENCE.finditer(record["text"]):
        short = rt.ALIASES[m.group(1) or m.group(2)] if (m.group(1) or m.group(2)) else record["short"]
        ids += [f"{short}第{n}条" for n in re.findall(rf"第([{CN}]+)条", m.group(3))]
    return [i for i in dict.fromkeys(ids) if i in records and i != record["id"]]


def replacements(record, records):
    """这一条有款被废止的，返回废止它的新规定，如“《……解释（二）》第二十一条”。"""
    return [j for x in record.get("repealed", []) for j in references({**record, "text": x["by"]}, records)]


class State(TypedDict):
    question: str
    plan: dict  # plan 读出的工具和参数
    calculation: str  # 计算结果的说明；没有计算时为空
    ids: list[str]  # 资料里的条文，按加入的先后：计算依据、每次检索的前 5 条、顺着引用和废止补上的
    new: list[str]  # 最近一次检索新加入的条文，expand 只顺着它们找
    cited: list[str]  # expand 顺着引用补上的条文
    replacing: list[str]  # expand 补上的、废止旧款的新规定
    query: str  # 下一次检索用的问题；第一次是原问题
    searches: int  # 已经检索了几次
    order: list[str]  # 第一次检索的完整排序
    calls: int  # 调用了几次模型
    steps: list[str]  # 每一步做了什么，供打印
    answer: str
    used: list[str]  # 生成时实际放进资料的条文：超出字数预算的放不进去
    context: str
    prompt_tokens: int
    completion_tokens: int


class Workflow:
    """Agentic RAG 工作流。max_searches=1 时不判断资料够不够、只检索一次；expand=False 时不顺着引用和废止补条文。"""

    def __init__(self, retriever, max_searches=MAX_SEARCHES, expand=True):
        self.retriever, self.records, self.max_searches, self.follow = retriever, retriever.records, max_searches, expand
        graph = StateGraph(State)
        for name in ("plan", "calculate", "retrieve", "expand", "check", "generate"):
            graph.add_node(name, getattr(self, name))
        graph.add_edge(START, "plan")
        graph.add_conditional_edges("plan", lambda s: "retrieve" if s["plan"]["tool"] == NO_TOOL else "calculate",
                                    ["calculate", "retrieve"])
        graph.add_edge("calculate", "retrieve")
        graph.add_conditional_edges("retrieve", lambda s: END if s["answer"] else "expand", ["expand", END])
        graph.add_conditional_edges("expand", lambda s: "check" if s["searches"] < self.max_searches else "generate",
                                    ["check", "generate"])
        graph.add_conditional_edges("check", lambda s: "retrieve" if s["query"] else "generate", ["retrieve", "generate"])
        graph.add_edge("generate", END)
        self.graph = graph.compile()

    def plan(self, state):
        p = json_chat(PLAN.format(question=state["question"]), "plan", PLAN_SCHEMA)
        args = "，".join(f"{k}={p[k]}" for k in PARAMS.get(p["tool"], []) if p[k] is not None)
        step = f"规划：{p['need']}；" + ("不用计算" if p["tool"] == NO_TOOL else f"用“{p['tool']}”工具，参数 {args or '无'}")
        return {"plan": p, "calls": state["calls"] + 1, "steps": state["steps"] + [step]}

    def calculate(self, state):
        if not (result := call_tool(state["plan"])):
            return {"steps": state["steps"] + ["计算：缺少必填的参数，不计算"]}
        text, ids = result
        return {"calculation": text, "ids": ids, "steps": state["steps"] + [f"计算：{text}"]}

    def retrieve(self, state):
        retrieval = self.retriever.retrieve(state["query"], k=None)
        hits, first = [i for i, _ in retrieval["hits"]], not state["searches"]
        if first and (reply := gen.direct_reply(state["question"], retrieval, self.records)):
            return {"answer": reply, "order": hits, "searches": 1, "steps": state["steps"] + ["检索：条号直达，由程序直接回答"]}
        new = [i for i in hits[:K] if i not in state["ids"]]
        return {"ids": state["ids"] + new, "new": new, "searches": state["searches"] + 1,
                "order": hits if first else state["order"],
                "steps": state["steps"] + [f"检索“{state['query']}”：新增 {'、'.join(new) or '无'}"]}

    def expand(self, state):
        if not self.follow:
            return {}
        cited, replacing = [], []
        for i in state["new"]:
            cited += [j for j in references(self.records[i], self.records) if j not in state["ids"] + cited]
            replacing += [j for j in replacements(self.records[i], self.records) if j not in state["ids"] + cited + replacing]
        step = f"补全：顺着引用补上 {'、'.join(cited) or '无'}" + (f"；废止它的新规定 {'、'.join(replacing)}" if replacing else "")
        return {"ids": state["ids"] + cited + replacing, "cited": state["cited"] + cited,
                "replacing": state["replacing"] + replacing, "steps": state["steps"] + [step]}

    def check(self, state):
        context, _ = gen.build_context([self.records[i] for i in state["ids"]])
        result = json_chat(CHECK.format(context=context, question=with_calculation(state)), "check", CHECK_SCHEMA)
        step = "判断：资料够了" if result["enough"] else f"判断：资料不够，补充检索“{result['query']}”"
        return {"query": "" if result["enough"] else result["query"], "calls": state["calls"] + 1,
                "steps": state["steps"] + [step]}

    def generate(self, state):
        context, used = gen.build_context([self.records[i] for i in state["ids"]])
        answer, usage = gen.generate(with_calculation(state), context)
        left = len(state["ids"]) - len(used)
        step = f"生成：资料 {len(used)} 条" + (f"，另有 {left} 条超出 {gen.BUDGET} 字的预算没有放进去" if left else "")
        return {"answer": answer, "used": [r["id"] for r in used], "context": context, "calls": state["calls"] + 1,
                "prompt_tokens": usage.prompt_tokens, "completion_tokens": usage.completion_tokens,
                "steps": state["steps"] + [step]}

    def run(self, question):
        """走一遍工作流。返回一条记录，字段同 evaluation.answer_item（没有 id），另有每一步的记录。"""
        start = time.perf_counter()
        state = self.graph.invoke(initial(question))
        keys = ("order", "used", "context", "answer", "prompt_tokens", "completion_tokens", "steps", "calls", "calculation",
                "ids", "cited", "replacing", "searches")
        return {k: state[k] for k in keys} | {"seconds": time.perf_counter() - start}


def initial(question):
    """工作流的初始状态：只有问题，其余字段为空。"""
    return {"question": question, "plan": {}, "calculation": "", "ids": [], "new": [], "cited": [], "replacing": [],
            "query": question, "searches": 0, "order": [], "calls": 0, "steps": [], "answer": "", "used": [], "context": "",
            "prompt_tokens": 0, "completion_tokens": 0}


def with_calculation(state):
    """问题；有计算结果时，后面附上 <计算> 一段。"""
    return state["question"] + (CALC.format(calculation=state["calculation"]) if state["calculation"] else "")
