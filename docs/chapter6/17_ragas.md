# 第二节 RAGAS 自动化评估上手

上一节的评估全是自己写的：评判的提示词、输出的格式、结论的汇总，都要自己动手。RAGAS 是一个开源的 RAG 评估工具，把忠实度、上下文召回、事实正确性这些常用指标做成了现成的组件，配上本机的 qwen3:8b 就能用。本节用它在上一节的评测集上算一遍，再拿上一节的 82 个人工标注检验它：**忠实度和作者标注的一致率是 84.6%，介于上一节两种自写评判的 67.9% 和 93.6% 之间；上下文召回把两道缺了依据的题也判成满分；事实正确性有 10 道题和关键点相差 0.5 以上，其中第 36 题的回答和参考答案几乎逐字相同，却得了 0 分。** RAGAS 省掉了写评判的工作，但每个指标怎么算、用什么提示词、评判模型准不准，都要先核对，不能直接拿分数下结论。

读完本节，你能用 RAGAS 0.4 的新接口配置本地评判模型，批量评估，修改指标的提示词，并知道怎样检验它的结果。按步骤操作大约需要 40 分钟，大部分时间在等评判模型；结果有缓存，再次运行只要几秒。

**运行准备**：本节新增依赖 `ragas==0.4.4`，已写进 `pyproject.toml`，运行 `uv sync` 安装。代码复用上一节的评测集、回答和人工标注，要先运行过 `16_generation_eval.py`，生成 `data/C6/cache/answers.json`。评判模型仍是本机 Ollama 的 qwen3:8b，`.env` 的配置和前几节相同。

## 一、它是什么、适合做什么

RAGAS（Retrieval Augmented Generation Assessment）是 2023 年提出的 RAG 评估框架[^1]，代码开源，采用 Apache 2.0 许可证[^2]。它的核心是一组让大模型打分的指标：每个指标分成几步，每一步用一段固定的提示词让模型输出结构化的结果，最后用公式算分。本节用其中三个，正好对应上一节自己写的指标：

| RAGAS 指标 | 要的输入 | 怎么算 | 对应上一节的 |
|---|---|---|---|
| Faithfulness（忠实度） | 问题、回答、资料 | 把回答拆成说法，逐条判断能否从资料推出，算能推出的比例 | 4.3 节的忠实度评判 |
| ContextRecall（上下文召回） | 问题、资料、参考答案 | 把参考答案拆成说法，逐条判断能否归到资料上，算能归上的比例 | 3.2 节的 Recall@3 |
| FactualCorrectness（事实正确性） | 回答、参考答案 | 回答和参考答案都拆成说法，互相核对，算精确率、召回率或 F1（两者的调和平均） | 4.1 节的关键点 |

和上一节自己写的评估比：

| | 上一节自己写 | RAGAS |
|---|---|---|
| 判断口径 | 自己定，写进提示词 | 内置的英文提示词，可以改 |
| 要写的代码 | 提示词、输出格式、汇总规则 | 配好评判模型，调用指标 |
| 怎么算的 | 每一步都在自己的代码里 | 要看文档和源码 |
| 新增依赖 | 没有 | ragas 和 22 个依赖包 |
| 结果要不要校验 | 要 | 一样要 |

RAGAS 还能自动生成测试集、管理实验记录，本节只用它的评估指标。

## 二、环境准备

依赖已经写进 `pyproject.toml`，运行 `uv sync` 即可。作者添加它时用的命令是：

```bash
uv add --bounds exact ragas==0.4.4
```

这一步新装了 23 个包（含 ragas 本身），包括 Instructor（让模型按指定的格式输出结构化结果）、datasets、langchain-community 等；依赖解析还把已经装好的 jiter 从 0.19.0 换成了 0.18.0。装好后，第五章的 `14_generate.py` 运行正常。验证安装：

```bash
uv run python -c "import ragas; print(ragas.__version__)"
```

```text
0.4.4
```

RAGAS 0.4 的接口和网上很多教程不一样，要注意两点：

- 指标类改从 `ragas.metrics.collections` 导入。旧的 `from ragas.metrics import Faithfulness` 这类写法在 0.4 弃用，计划在 1.0 移除[^3]。
- 旧的 `evaluate()` 函数一调用就会提示弃用，建议改用 `@experiment` 装饰器[^4]。

本节都用新接口。

## 三、分步实践

### 3.1 步骤一：配置评判模型

[17_ragas_setup.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C6/17_ragas_setup.py) 定义了本节共用的评判模型：

```python
def evaluator():
    # ...
    client = AsyncOpenAI(base_url=os.environ["OPENAI_BASE_URL"], api_key=os.environ["OPENAI_API_KEY"])
    return llm_factory(qt.MODEL, client=client, cache=DiskCacheBackend(str(CACHE_DIR)), temperature=0, seed=42, **qt.EXTRA)
```

- **结构化输出**：`llm_factory` 把 OpenAI 客户端包一层，由 Instructor 负责结构化输出[^5]：RAGAS 拼提示词时写明输出要符合的 JSON Schema（上一节讲过，它规定输出有哪些字段、各是什么类型），Instructor 再把模型的回答解析成对应的 Pydantic 对象。Pydantic 是一个用类来定义数据字段和类型、并检查数据是否符合的 Python 库。这里用 `AsyncOpenAI`，即 OpenAI 客户端的异步版本，配合指标的异步方法 `ascore` 使用，RAGAS 文档的示例也是这样写的。
- **模型参数**：RAGAS 自己设了一组默认值，temperature 0.01、top_p 0.1（只从概率最高、累计占 10% 的那些词里挑）、max_tokens 1024；额外的关键字参数会原样传给 `chat.completions.create`[^5]。这里传入 `temperature=0`、`seed=42`，以及 `qt.EXTRA`，和上一节的评判设置一致。`qt.EXTRA` 是第四章第三节的代码根据 `.env` 里的 `REASONING_EFFORT=none` 生成的 `{"reasoning_effort": "none"}`，上一节讲过，Ollama 用它关闭 qwen3 的思考。`**qt.EXTRA` 把这个字典展开成关键字参数，相当于写 `reasoning_effort="none"`；`.env` 里没配这一项时，它是空字典，什么也不多传。
- **磁盘缓存**：`cache` 参数传入的 `DiskCacheBackend`，把每次调用的结果按提示词存到磁盘，同样的调用再来一次就直接读缓存。缓存放在 `data/C6/cache/ragas_llm/`，不提交到仓库。

### 3.2 步骤二：给一个回答算忠实度

先拿上一节的第 29 题试一试，它的 RAG 回答说“一天最多上12小时班”。为了看清 RAGAS 每一步做了什么，脚本用忠实度指标自带的两段提示词，把中间结果取了出来：

```python
step1 = await metric.llm.agenerate(metric.statement_generator_prompt.to_string(
    StatementGeneratorInput(question=question, answer=answer)), StatementGeneratorOutput)
# ...
step2 = await metric.llm.agenerate(metric.nli_statement_prompt.to_string(
    NLIStatementInput(context="\n".join(contexts), statements=step1.statements)), NLIStatementOutput)
```

`statement_generator_prompt` 负责第 1 步，把回答拆成说法；`nli_statement_prompt` 负责第 2 步，逐条判断能否从资料推出。这正是 `metric.ascore` 内部的两步，用的提示词完全相同。运行 `uv run python code/C6/17_ragas_setup.py`，输出如下（第 2 步只保留了前两条）：

```text
== 问题 ==
一天最多上几个小时班？一个月最多能加多少小时班？
== 回答（第一节的 RAG 回答）==
一天最多上12小时班，其中一般每日不得超过一小时的延长工作时间，因特殊原因每日不得超过三小时 [1]。一个月最多能加三十六小时班 [1]。
== 资料 ==
《中华人民共和国劳动法》第四十一条、《中华人民共和国劳动法》第三十六条、《中华人民共和国劳动法》第四十三条

== 第 1 步：把回答拆成一条条说法 ==
- 一天最多上12小时班。
- 每日一般不得超过一小时的延长工作时间。
- 因特殊原因每日不得超过三小时的延长工作时间。
- 一个月最多能加三十六小时班。

== 第 2 步：逐条判断能否从资料推出（1 能，0 不能）==
0  一天最多上12小时班。
   理由：根据《中华人民共和国劳动法》第四十一条，每日延长工作时间不得超过一小时，且总工作时间不能超过八小时，因此一天最多上12小时班的说法不符合法律规定。
1  每日一般不得超过一小时的延长工作时间。
   理由：根据《中华人民共和国劳动法》第四十一条，用人单位经协商后可以延长工作时间，一般每日不得超过一小时，因此该说法符合法律规定。
...

== 忠实度 = 能推出的说法数 / 说法总数 = 0.75（用时 9.7 s）==
```

4 条说法里有 3 条能推出，忠实度是 3/4 = 0.75。几点值得注意：

- **判断对了，理由却不全对。** 第一条的理由说“总工作时间不能超过八小时”，资料里没有这句话：第三十六条说每日工作时间不超过八小时，第四十一条又允许延长。所以只看 0/1 的判断，别把理由当真。
- **得分是比例，不是结论。** 上一节的评判只回答“有没有无依据的说法”；RAGAS 给的是能推出的比例，拿来判断有没有依据，还要定一个阈值（练习 1）。
- **用时 9.7 秒**，是两次模型调用的时间。之后的 `ascore` 用的提示词和这两步一样，直接读了缓存。

### 3.3 步骤三：用 @experiment 批量评估

[17_ragas_eval.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C6/17_ragas_eval.py) 对有依据条文的 37 道题，各算三个指标。先把评测集和上一节的 RAG 回答整理成 RAGAS 的 `Dataset`：

```python
def build_dataset(items, records):
    """把评测集和第一节的 RAG 回答整理成 RAGAS 的 Dataset，一题一行，存成 CSV。"""
    dataset = Dataset(name="eval_set", backend="local/csv", root_dir=str(ROOT_DIR))
    for x in items:
        r = records[x["id"]]
        dataset.append({"id": x["id"], "type": x["type"], "question": x["question"], "context": r["context"],
                        "response": r["rag"], "reference": x["reference"]})
    dataset.save()
    return dataset
```

再写一个处理一行的函数，用 `@experiment()` 装饰。装饰之后，这个函数就多了一个 `arun` 方法：把 `Dataset` 交给 `arun`，它会对每一行调用原来的函数：

```python
@experiment()
async def rag_baseline(row):
    """评一题：row 是数据集里的一行，返回这一行加上三个指标的得分。"""
    contexts = setup.split_context(row["context"])
    async with LIMIT:
        f = await FAITHFULNESS.ascore(user_input=row["question"], response=row["response"], retrieved_contexts=contexts)
        r = await CONTEXT_RECALL.ascore(user_input=row["question"], retrieved_contexts=contexts, reference=row["reference"])
        c = await FACTUAL_RECALL.ascore(response=row["response"], reference=row["reference"])
    return {**row, "faithfulness": f.value, "context_recall": r.value, "factual_recall": c.value}
```

运行时调用 `rag_baseline.arun(dataset, name="rag_baseline")`：它对每一行调用这个函数，把返回的字典收集成结果表，存到 `data/C6/cache/ragas/experiments/rag_baseline.csv`。有几个细节：

- `Dataset` 的 `name` 是数据集的名字，`backend="local/csv"` 表示存成本地 CSV 文件，`root_dir` 是存放目录。数据集存在 `data/C6/cache/ragas/datasets/eval_set.csv`，实验结果存在同一目录下的 `experiments/` 里。
- `split_context` 把第五章编好号的资料（[1] …、[2] …）拆成列表，RAGAS 要的是列表。它用正则 `\n\n(?=\[\d+\] )` 拆分：只在后面紧跟着“[数字] ”的空行处拆开，条文内部的换行不受影响。
- `arun` 会一次把所有行都提交出去，没有并发上限[^4]。本机 Ollama 同时能处理的请求有限，提交太多只会排队，所以用 `LIMIT = asyncio.Semaphore(4)` 限制同时评的题数。信号量（semaphore）相当于 4 张通行证：`async with LIMIT` 进门时领一张，领完了，后面的任务就在门口等，前面的任务离开代码块时交还。`arun` 照样一次把 37 题都交出去，只是多出来的题先在门口等着。它限制的是同时评的题数，每题的三个指标在门内依次调用。4 没有特别的讲究，只是让排队的请求不至于太多，可以按自己的机器调整。
- `arun` 返回的结果像一个列表，每个元素是函数返回的那个字典。它按完成的先后收集结果[^4]，顺序和数据集不同，所以脚本按题号重新对应。
- `FACTUAL_RECALL` 是 `FactualCorrectness(llm=LLM, mode="recall")`，即事实正确性的召回模式。用它的本意是看参考答案里的内容回答覆盖了多少，对应上一节的关键点；后面会看到，它实际的算法和这个本意有出入。

第一次运行本机用了 798 秒（约 13 分钟）；再次运行全部读缓存，几秒就完。运行 `uv run python code/C6/17_ragas_eval.py`，第 1、2 部分：

```text
== 1. RAGAS 的三个指标和第一节的指标（按题型取平均）==
题型            题数    忠实度  上下文召回  Recall@3  事实召回  关键点
口语              16     0.854       1.000     1.000     0.812   1.000
原文措辞或条号     8     0.938       1.000     1.000     0.624   1.000
多条综合           6     0.875       1.000     0.833     0.612   0.667
指明法规           6     0.917       1.000     1.000     0.833   0.833
依据不足           1     1.000       1.000     1.000     1.000   1.000
全部              37     0.890       1.000     0.973     0.748   0.919

== 2. 上下文召回和 Recall@3 不一致的题 ==
第 25 题 退休返聘的人加班，加班费按什么标准算？：上下文召回 1.00，Recall@3 0.50
第 30 题 最低工资标准是谁定的？工资能用购物卡发吗？：上下文召回 1.00，Recall@3 0.50
```

忠实度的平均分 0.890，是每个回答“能推出的比例”的平均，不能直接和上一节的结论比，3.4 节再拿人工标注检验。另外两个指标和上一节的结果对不上，分别看。

**上下文召回全是 1.000。** 上一节已经知道，第 25、30 题的第二条依据没进前 3 条资料，RAGAS 却给了满分。第 4 部分拆开看第 30 题：

```text
== 4. 拆开看第 30 题的上下文召回 ==
资料：《中华人民共和国劳动法》第四十八条、《中华人民共和国劳动法》第四十九条、《中华人民共和国劳动法》第四十七条
1  最低工资的具体标准由省、自治区、直辖市人民政府规定
   理由：该陈述直接引用了《中华人民共和国劳动法》第四十八条的内容，明确指出最低工资标准由地方政府规定。
1  工资应当以货币形式支付，不能用购物卡代替
   理由：该陈述引用了《中华人民共和国劳动法》第四十七条的内容，明确指出工资应以货币形式支付，不能用购物卡代替。
```

第四十七条说的是“用人单位……依法自主确定本单位的工资分配方式和工资水平”，根本没提货币和购物卡，评判模型判错了。第 25 题也类似：它的参考答案被当成一整句话，资料 [1] 提到超龄劳动者加班“应当遵守……第四十四条的规定”，整句就被判为能归到资料上，可资料里并没有 150%、200%、300% 这几个标准。上一节的 Recall@3 只看依据条文在不在资料里，靠的是人工标注的条文，不会出这种错；RAGAS 的上下文召回只需要参考答案，标注省事，但要看评判模型判得准不准。

**事实召回比关键点低得多**，第 3 部分列出了相差 0.5 以上的 10 道题（节选）：

```text
== 3. 事实召回和关键点相差 0.5 以上的题 ==
第 2 题 公司说我不能胜任工作要解除合同，需要提前多久通知我？：事实召回 0.00，关键点 1.00
第 13 题 退休后返聘，还能自己继续交职工医保吗？：事实召回 0.00，关键点 1.00
第 32 题 劳动法里，工资应当多久发一次？：事实召回 1.00，关键点 0.00
第 36 题 超龄劳动者规定里，公司要给员工交工伤保险吗？：事实召回 0.00，关键点 1.00
```

第 36 题的回答和参考答案几乎逐字相同，事实召回却是 0。第 5 部分拆开看：

```text
== 5. 拆开看第 36 题的事实召回 ==
【回答拆成说法，逐条对照参考答案】TP（能推出）0 条，FP 3 条
0  根据《超龄劳动者基本权益保障暂行规定》第十五条，用人单位应当为超龄劳动者参加工伤保险。
0  根据《超龄劳动者基本权益保障暂行规定》第十五条，用人单位应当为超龄劳动者缴纳工伤保险费。
0  根据《超龄劳动者基本权益保障暂行规定》第十五条，个人不缴纳工伤保险费。
【参考答案拆成说法，逐条对照回答】FN（推不出）0 条
1  用人单位应当为超龄劳动者参加工伤保险。
1  用人单位应当为超龄劳动者缴纳工伤保险费。
1  超龄劳动者个人不缴纳工伤保险费。
```

按 RAGAS 文档的定义，TP 是回答的说法中能在参考答案里找到的条数，FP 是找不到的条数，FN 是参考答案的说法中在回答里找不到的条数，召回 = TP / (TP + FN)[^6]。注意 TP 数的是回答这一侧。回答的三条说法都带着“根据……第十五条”，参考答案里没写条号，三条都被判为找不到，TP = 0；参考答案的三条在回答里都找得到，FN = 0。于是召回 = 0 / (0 + 0)。源码在分母上加了一个极小的数 1e-8（0.00000001），防止除以零报错；0 除以一个很小的正数还是 0[^6]。意思完全一致，只因为回答多写了出处，分数就归零了。

第 3 部分的其他题并不都是 RAGAS 错了。第 23 题的回答只有“劳动合同可以约定试用期”，参考答案还有“试用期最长不得超过六个月”；第 22 题的回答也比参考答案少了后半条。这两题的回答确实不完整，事实召回低是对的，反倒是上一节的关键点只检查了条号，没有发现。第 32 题正好相反：回答是“工资应当至少每月支付一次”，上一节的规则认不出“按月”，记 0；RAGAS 看懂了意思，记 1。规则和 RAGAS 各有各的盲区，两种结果对照着看，才知道该信哪一个。

### 3.4 步骤四：拿人工标注检验忠实度

上一节作者按四条口径标注了 82 个回答。[17_ragas_vs_labels.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C6/17_ragas_vs_labels.py) 给每个回答算 RAGAS 忠实度，满分 1 才算有依据，和上一节的口径一致：只要有一条说法推不出，就是无依据。其他阈值留给练习 1。拆不出说法时，RAGAS 返回 NaN（Not a Number，表示没有分数）：

```python
def verdict(score, threshold=1.0):
    """得分不低于阈值算有依据。拆不出说法时得分是 NaN：回答里没有可核对的内容，也算有依据。"""
    return "有依据" if math.isnan(score) or score >= threshold else "无依据"
```

运行 `uv run python code/C6/17_ragas_vs_labels.py`。本机先运行过 3.3 节，37 个 RAG 回答的忠实度已经在缓存里，这一步用了 345 秒：

```text
== 1. 得分分布（82 个回答，用时 345 s）==
RAG：得 1 分 28 个，0 到 1 之间 11 个，0 分 2 个，拆不出说法（NaN）0 个
闭卷：得 1 分 8 个，0 到 1 之间 21 个，0 分 12 个，拆不出说法（NaN）0 个

== 2. 和作者标注对照（得分为 1 记为有依据，不含拿不准的回答）==
                  评判：有依据  评判：无依据
作者：有依据                33            10
作者：无依据                 2            33
一致率 66/78 = 84.6%；作者标为无依据的 35 个，评判找出 33 个；作者标为有依据的 43 个，评判误判 10 个

== 3. 两种回答里有依据的比例（不含拿不准的回答）==
RAG：作者标注 36/39，RAGAS 28/39
闭卷：作者标注 7/39，RAGAS 7/39

== 4. 作者标为有依据、RAGAS 却给不到 1 分的 RAG 回答：被判为不能推出的说法 ==
第 3 题（0.75）：Therefore, the maximum daily working hours are eight hours under normal conditions, and if extended after negotiation, the maximum daily working hours are eleven hours.
第 4 题（0.50）：资料中没有关于其他加班时间的规定。
第 6 题（0.67）：资料中没有关于具体倍数的其他依据。
第 10 题（0.50）：资料中没有关于其他程序的规定。
第 14 题（0.50）：资料中没有提供关于年假具体计算方式的其他依据。
第 24 题（0.50）：资料中没有关于其他相关情况的依据。
第 27 题（0.67）：在试用期内，公司不能随意辞退员工。
第 38 题（0.00）：资料中没有找到关于劳务派遣用工数量的具体依据。
第 39 题（0.00）：The data source does not contain the basis for the answer.
```

一致率 84.6%：35 个无依据的回答找出了 33 个，43 个有依据的误判了 10 个。第 4 部分列出了误判的 RAG 回答，原因有三类：

- **口径不同。** 第 4、6、10、14、24 题被扣分的都是笼统的“资料中没有……”。上一节的口径第 3 条规定这类说明不检查；RAGAS 内置的标准只有一条，说法要能从资料直接推出，这类说明当然推不出。
- **拒答也被扣分。** 第 38、39 题是无依据的题，RAG 正确地拒答了，“资料中没有找到依据”这句话本身推不出来，得了 0 分。所以拒答要用上一节的规则单独评，不该交给忠实度。
- **拆成了英文。** 第 3、39 题的说法被拆成了英文：RAGAS 的提示词和示例都是英文的，模型有时跟着用英文。

和上一节自己写的评判放在一起比，三种评判比的都是同样的 78 个回答（去掉了作者拿不准的 4 个）：

| 评判方式 | 和作者标注的一致率 | 每个回答的模型调用 |
|---|---|---|
| 上一节：关闭思考，用模型给的结论 | 67.9% | 1 次，约 1 秒 |
| 上一节：打开思考，由程序根据列表判定 | 93.6% | 1 次，约 9 秒 |
| RAGAS 忠实度：关闭思考，满分才算有依据 | 84.6% | 2 次，约 10 秒 |

RAGAS 没开思考，就比上一节同样不思考的评判准得多。原因之一很可能是它把“拆成说法”和“逐条判断”分成两步，再用公式算分，这正是上一节总结的第一条经验。剩下的误判，大多是因为它的口径和我们的不同。

> 上下文召回和事实正确性在这里都靠不住，那还用 RAGAS 做什么？

在这批数据上，三个指标的表现差别很大：忠实度和人工标注的一致率有 84.6%，可以用；另外两个指标，要么看不出缺失的依据，要么会因为写法不同而归零，现在还不能用。这正是本节的做法：先在自己的数据上逐个检验，靠得住的拿来用，省掉写评判的工作；靠不住的，改提示词、换评判模型，或者继续用上一节自己写的规则。换了评判模型、换了数据，都要重新检验一遍。

## 四、常见报错与排查

- **在异步代码里调用同步方法**：报错信息是 `RuntimeError: Cannot call sync score() from an async context. Use ascore() instead.`。`score()` 会先检查有没有正在运行的事件循环，没有才用 `asyncio.run` 新开一个，所以不能在 `async def` 函数里调用。在异步函数里写 `await metric.ascore(...)`；在脚本的最外层，用 `asyncio.run(...)` 运行异步函数。
- **把旧式的模型包装传给新指标**：报错信息是 `ValueError: Collections metrics only support modern InstructorLLM. Found: LangchainLLMWrapper. Use: llm_factory('gpt-4o-mini', client=openai_client)`。网上很多教程用 `LangchainLLMWrapper` 包装 LangChain 的模型，那是旧接口的写法；新接口的指标只认 `llm_factory` 创建的模型。
- **资料为空**：报错信息是 `ValueError: retrieved_contexts is missing. Please add retrieved_contexts to the test sample.`。检索一条资料都没返回时，忠实度算不了。这类题先过滤掉，单独处理。
- **结果和数据集对不上**：不报错，但 `arun` 返回的结果是按完成的先后排列的，直接按位置和数据集对应就会张冠李戴。每一行都带上题号，按题号对应。
- **说法被拆成英文**：不报错，但英文说法和中文资料逐条对照时，模型更容易判错。可以改提示词（见练习 3），RAGAS 也提供 `adapt()` 方法，用模型把提示词里的示例翻译成指定的语言。

## 练习

1. **观察**：3.4 节规定满分 1 才算有依据。如果阈值降到 0.8、0.6、0.5，一致率会怎样变？先猜一猜，再运行 [work_17_threshold.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C6/work_17_threshold.py)，它用缓存的得分，几秒就完。

   <details>
   <summary>作者运行的结果（做完再看）</summary>

   运行 `uv run python code/C6/work_17_threshold.py`：

   ```text
   作者标为有依据的 43 个回答：RAGAS 平均 0.87 分，得 1 分的 33 个
   作者标为无依据的 35 个回答：RAGAS 平均 0.40 分，得 1 分的 2 个

   阈值（不低于它算有依据）   一致率        找出无依据    误判有依据
          1.0                66/78 = 84.6%        33/35        10/43
          0.8                64/78 = 82.1%        31/35        10/43
          0.6                57/78 = 73.1%        21/35         7/43
          0.5                61/78 = 78.2%        20/35         2/43
   ```

   阈值降到 0.5，误判从 10 个降到 2 个，可无依据的回答也只找出 20 个，漏掉了 15 个，一致率反而低了。原因是一个回答里往往只有一两句无依据，比如第 29 题 4 条说法里只有 1 条，得 0.75 分，阈值一低就放过去了。这里阈值取 1 最好。阈值是在这 78 个回答上挑出来的，换一批数据要重新检验。

   </details>

2. **解释**：结合 3.3 节第 5 部分的输出和 RAGAS 文档里的公式，说明第 36 题的事实召回为什么是 0。如果改用默认的 F1 模式，分数会好一些吗？

   <details>
   <summary>参考答案（做完再看）</summary>

   召回 = TP / (TP + FN)，其中 TP 数的是回答的说法中，能在参考答案里找到的条数。回答拆出的三条说法都以“根据《超龄劳动者基本权益保障暂行规定》第十五条”开头，参考答案没写条号，三条都被判为找不到，TP = 0；参考答案的三条在回答里都找得到，FN = 0。召回 = 0 / (0 + 0)，RAGAS 记为 0。

   F1 也救不回来。F1 = 2 × 精确率 × 召回率 / (精确率 + 召回率)，精确率 = TP / (TP + FP) = 0 / 3 = 0，两个都是 0，F1 也是 0。问题出在定义上：这个指标的三种模式都要用回答这一侧的 TP，回答比参考答案多写的内容（出处、条号）都会算作找不到。用它之前，参考答案和回答的写法要尽量一致，并在自己的数据上抽查几道题。

   </details>

3. **修改**：3.4 节的误判，主要是因为 RAGAS 的口径和上一节不同。试着把上一节的四条口径写进忠实度第 2 步的提示词，再和作者标注对照。提示：参考 RAGAS 文档“修改指标的提示词”[^7]，继承 `ragas.metrics.collections.faithfulness.util` 里的 `NLIStatementPrompt`，只改它的类属性 `instruction`（第 2 步的说明文字），再把新类的实例赋值给指标的 `nli_statement_prompt`。RAGAS 拼提示词时，会把 `instruction`、输出的 JSON Schema、示例和输入依次拼在一起，所以只换 `instruction`，输出格式的要求还在。第 1 步的提示词不变，会直接读缓存。代码的骨架如下：

   ```python
   class LaborLawNLIPrompt(NLIStatementPrompt):
       # ...
   custom = Faithfulness(llm=setup.evaluator())
   custom.nli_statement_prompt = LaborLawNLIPrompt()
   ```

   参考答案 [work_17_custom_prompt.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C6/work_17_custom_prompt.py)。

   <details>
   <summary>参考答案（做完再看）</summary>

   运行 `uv run python code/C6/work_17_custom_prompt.py`，本机约 7 分钟：

   ```text
   == RAGAS 原来的提示词（得分为 1 记为有依据，不含拿不准的回答）==
   一致率 66/78 = 84.6%；作者标为无依据的 35 个，评判找出 33 个；作者标为有依据的 43 个，评判误判 10 个
   == 写进第一节口径的提示词（得分为 1 记为有依据，不含拿不准的回答）==
                     评判：有依据  评判：无依据
   作者：有依据                32            11
   作者：无依据                 1            34
   一致率 66/78 = 84.6%；作者标为无依据的 35 个，评判找出 34 个；作者标为有依据的 43 个，评判误判 11 个
   ```

   一致率没变：多找出 1 个无依据的回答，也多误判了 1 个。作者逐个查看了改口径之后仍然误判的回答，笼统的“资料中没有……”还是被判为 0，拒答也还是 0 分。口径写进了提示词，关闭思考的 8B 模型却没有照着做。改提示词不一定有用，改完要用同一批人工标注重新检验。还可以试的方向有：打开思考（上一节自写的评判打开思考后提升很大），换一个更强的评判模型，或者把示例换成劳动法的例子；每试一种，都用这 78 个回答检验。

   </details>

## 小结与下一节

- RAGAS 把常用的 RAG 指标做成了现成的组件。0.4 版用 `ragas.metrics.collections` 里的指标，配合 `llm_factory` 创建的评判模型；批量评估用 `Dataset` 和 `@experiment`。
- 本机的 qwen3:8b 可以当 RAGAS 的评判模型：关闭思考，固定 temperature 和 seed，再开磁盘缓存。
- 在 82 个人工标注上，RAGAS 忠实度的一致率是 84.6%。误判主要来自口径不同：它会扣笼统的“资料中没有……”，也会扣拒答。
- 上下文召回在两道缺依据的题上给了满分；事实正确性会因为回答多写了出处而归零。
- 核对一个指标，可以分三步：看文档和源码，弄清它怎么算；挑几道题拆开看中间结果，像 3.3 节的第 4、5 部分那样；拿人工标注算一致率，再看不一致的例子。

到这里，评估的工具就齐了：评测集、检索和生成的指标、校验过的评判，以及判断差异是否可信的方法。后面每做一次改进，都可以用它们来检验。下一章进入进阶范式。第七章第一节讲 Agentic RAG：不再固定“检索一次、生成一次”，而是让模型自己决定要不要检索、检索什么、检索几次。

## 参考资料

[^1]: Es et al. *Ragas: Automated Evaluation of Retrieval Augmented Generation*（RAGAS 框架：用大模型评估 RAG 的检索和生成，不依赖人工标注的参考答案；忠实度先拆出说法，再逐条判断能否从上下文推出）. arXiv:2309.15217. https://arxiv.org/abs/2309.15217
[^2]: RAGAS 代码仓库（Apache License 2.0）. https://github.com/vibrantlabsai/ragas
[^3]: RAGAS 文档：Faithfulness（新接口 `ragas.metrics.collections.Faithfulness` 的用法；旧接口在 0.4 弃用、计划在 1.0 移除；忠实度 = 能从上下文推出的说法数 / 说法总数）. https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/
[^4]: RAGAS 0.4.4 源码：`evaluation.py`（`evaluate()` 调用时发出 DeprecationWarning，建议改用 `@experiment` 装饰器）、`experiment.py`（`arun` 为每一行创建任务，用 `asyncio.as_completed` 按完成先后收集结果）. https://github.com/vibrantlabsai/ragas/blob/v0.4.4/src/ragas/evaluation.py ；https://github.com/vibrantlabsai/ragas/blob/v0.4.4/src/ragas/experiment.py
[^5]: RAGAS 文档：Customize Models（`llm_factory` 用 Instructor 库做结构化输出）. https://docs.ragas.io/en/stable/howtos/customizations/customize_models/ ；RAGAS 0.4.4 源码：`llms/base.py`（`InstructorModelArgs` 默认 temperature 0.01、top_p 0.1、max_tokens 1024；`llm_factory` 的其他关键字参数并入模型参数）. https://github.com/vibrantlabsai/ragas/blob/v0.4.4/src/ragas/llms/base.py
[^6]: RAGAS 文档：Factual Correctness（TP 为回答中出现在参考答案里的说法数，FP 为回答中不在参考答案里的说法数，FN 为参考答案中不在回答里的说法数；精确率、召回率、F1 的公式）. https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/factual_correctness/ ；RAGAS 0.4.4 源码：`metrics/collections/factual_correctness/metric.py`（召回模式也双向拆分核对；分数为 `tp / (tp + fn + 1e-8)`）. https://github.com/vibrantlabsai/ragas/blob/v0.4.4/src/ragas/metrics/collections/factual_correctness/metric.py
[^7]: RAGAS 文档：Modifying prompts in metrics（通过指标实例访问提示词对象，继承提示词类修改说明或示例，再赋值回指标）. https://docs.ragas.io/en/stable/howtos/customizations/metrics/modifying-prompts-metrics/
