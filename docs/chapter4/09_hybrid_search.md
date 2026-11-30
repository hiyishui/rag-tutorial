# 第一节 混合检索：BM25 与向量检索互补

第三章的向量检索看的是大意，[第三章第一节](../chapter3/06_embeddings.md)已经看到，它分不清条号、数字这类需要逐字对上的信息；[第一章第二节](../chapter1/02_minimal_rag.md)的关键词查找正好相反，“加班费”在法条里一个字也找不到，因为法条写的是“延长工作时间”“工资报酬”。混合检索（hybrid search）把这两种方法合起来用：**一路按关键词打分（BM25），一路按向量相似度打分，再把两份排名融合成一份。** 在本节的 24 个问题上，单用向量检索，正确条文排第 1 的有 17 题；单用 BM25 有 16 题；两路用 RRF 融合后有 19 题。但融合不是处处更好：某一路完全没找到时，融合会把另一路排在前面的正确条文拉下去，这要靠下一节的重排序来补救。

本节先手写 BM25，看它怎样打分、在哪里失败；再讲 RRF 和加权两种融合方法，在 24 个问题上对比；最后用 Milvus 内置的 BM25 全文检索做混合检索，并接入 LangChain。按步骤操作大约需要 25 分钟。

**运行准备**：本节新增依赖中文分词库 jieba（`jieba==0.42.1`），已经写进 `pyproject.toml`，在项目根目录运行 `uv sync` 安装。`09_bm25.py` 只做分词和计数，不需要 Ollama；其余脚本和两道练习的参考答案都要用 bge-m3 计算向量，需要 Ollama 在运行，`.env` 的配置和[第三章第一节](../chapter3/06_embeddings.md)相同。报 `ModuleNotFoundError: No module named 'jieba'` 时，在项目根目录运行 `uv sync`；Ollama 和 Milvus 相关的报错，分别按第三章第一节“运行准备”和[第三章第三节](../chapter3/08_milvus.md)第四部分的表格排查。

## 一、问题与动机

### 1.1 要解决的问题

本节用两组问题测试：[第二章第二节](../chapter2/05_text_chunking.md)的 16 个口语问题，以及新编的 8 个“原文措辞或条号”问题，存放在 [data/C4/exact_eval.json](https://github.com/hiyishui/rag-tutorial/blob/main/data/C4/exact_eval.json)。后者模拟另一类常见的提问：直接问条号（“第七十九条讲的是什么”），或者照抄在合同、通知里看到的原话（“平均每周工作时间不超过四十四小时”）。每题都标好了正确条文。

先看结果。下面是第三部分对比脚本的输出节选，每一列是正确条文在这种方法下排第几：

```text
题号  BM25  向量   RRF  加权  问题
  5    60     2     5     2  周末加班没有调休，加班费怎么算？
 15    17     2     4     5  年假没休，公司要怎么补偿？
 17     2     5     2     3  劳动法第四十四条规定了什么？
 18     1     9     3     1  第七十九条讲的是什么？
 19     1     2     1     1  哪一条规定了百分之三百的工资报酬？
```

两种检索各有各的盲区：

- **口语问题，BM25 找不到。** 第 5 题问“周末加班”“调休”“加班费”，正确条文《劳动法》第四十四条写的是“休息日”“补休”“工资报酬”，一个关键词都对不上，BM25 把它排到第 60 名；向量检索看大意，排第 2 名。
- **条号和数字，向量检索不准。** 第 18 题问“第七十九条”，向量检索排在前面的是第七十条、第五十九条、第七十六条、第七十一条，第七十九条只排第 9 名：嵌入模型分不清这些相近的条号（第三章第一节 2.3 节）。BM25 能逐字对上“七十九”，排第 1 名。

### 1.2 为什么不能简单处理

> 只用其中一种不行吗？

不行。上面的例子说明，两种方法失败在不同类型的问题上。用户的问法事先无法控制，只用一种，总有一类问题答不好。

> 那把两路的结果合在一起，按分数统一排序呢？

两路的分数没法直接比较。余弦相似度在 −1 到 1 之间，本项目的数据里一般是 0.3 到 0.8；BM25 的分数没有上限，第 19 题排第一的条文得了 29.14 分（见 2.1 节），而且问题越长、对上的词越多，分数就越高。直接混在一起排，几乎总是 BM25 说了算。所以融合要么只看名次（RRF），要么先把分数缩放到同一个范围再加权，这是第二部分的两种方法。

> 第一章第二节的关键词查找（`in` 判断子串）不就是关键词检索吗？

它只能回答“有没有”，不能回答“有多相关”：一个问题里有好几个词，哪个词更重要？一条法条里某个词出现好几次，算不算更相关？BM25 用词的稀有程度、出现次数和文本长度给出一个分数，下一部分就讲它怎么算。

## 二、混合检索的几种策略

### 2.1 BM25：按关键词打分

BM25 是信息检索（从大量文档中找出和查询相关的文档，搜索引擎就是典型应用）领域使用了几十年的经典打分方法[^1]，Elasticsearch 默认的相关度算法就是它，Milvus 的全文检索也用它。它分四步：

1. **分词**：把问题和条文都切成词。中文词之间没有空格，要靠分词工具，本节用 jieba。jieba 的“搜索引擎模式”在普通切分的基础上，把长词里的短词也切出来，让更多相关的条文能被找到（jieba 的说明称之为提高召回率）[^2]，Milvus Lite 的中文分词默认就用这种模式[^3]。
2. **稀有程度（IDF，inverse document frequency，逆文档频率）**：一个词出现在越少的条文里，越能区分条文，权重越高。“的”几乎每条都有，没有区分度；“补休”只有一条有，一旦对上，就是很强的信号。
3. **出现次数（词频，term frequency，TF）**：一个词在条文里出现得越多，得分越高，但增长会越来越慢，出现 8 次不等于 8 倍的分。
4. **长度归一化**：长条文更容易“碰巧”包含某个词，所以条文越长，打的折扣越大。

最后把问题里每个词的得分加起来，就是这条法条的 BM25 分数：

$$\text{score}(D, Q) = \sum_{t \in Q} n_t \cdot \text{IDF}(t) \cdot \frac{f(t, D)\,(k_1 + 1)}{f(t, D) + k_1 \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

$$\text{IDF}(t) = \ln\left(\frac{N - \text{df}(t) + 0.5}{\text{df}(t) + 0.5} + 1\right)$$

逐项解释：

- $Q$ 是问题，$D$ 是一条法条，$t$ 是问题里的一个词，$n_t$ 是这个词在问题里出现的次数。
- $N$ 是法条总数，本节是 141；$\text{df}(t)$ 是包含词 $t$ 的法条数。
- $f(t, D)$ 是词 $t$ 在法条 $D$ 里出现的次数，即词频；$|D|$ 是这条法条的词数，$\text{avgdl}$ 是所有法条的平均词数，本节约 56。
- $k_1$ 控制词频的饱和速度，越小饱和得越快；$b$ 控制长度归一化的力度，0 表示不考虑长度，1 表示完全按长度折算。本节取 $k_1 = 1.5$、$b = 0.75$，和 Milvus Lite 的默认值相同[^3]。

代入一组数字。“补休”只出现在 1 条法条里，$\text{IDF} = \ln\left(\frac{141 - 1 + 0.5}{1 + 0.5} + 1\right) = \ln 94.67 \approx 4.55$；“的”出现在 119 条里，$\text{IDF} = \ln\left(\frac{22.5}{119.5} + 1\right) \approx 0.17$。再看词频：“工资”在《劳动法》第四十四条里出现 8 次，这条有 115 个词，长度因子是 $1 - 0.75 + 0.75 \times \frac{115}{55.95} \approx 1.79$，“工资”的 IDF 是 2.35，所以它的得分是 $2.35 \times \frac{8 \times 2.5}{8 + 1.5 \times 1.79} \approx 4.40$。如果只出现 1 次，得分是 $2.35 \times \frac{2.5}{1 + 1.5 \times 1.79} \approx 1.60$。出现 8 次，得分只是出现 1 次的 2.75 倍左右。

[09_bm25.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/09_bm25.py) 把这个公式写成了一个类：

```python
def tokenize(text):
    """与 Milvus Lite 的 jieba 分词器相同：搜索模式（长词再切出其中的短词），去掉空白，英文转小写。"""
    return [t.strip().lower() for t in jieba.cut_for_search(text) if t.strip()]


class BM25:
    def __init__(self, texts, tokenizer=tokenize):
        self.tokenize = tokenizer  # 练习 1 会换成 jieba 的精确模式
        self.docs = [Counter(tokenizer(t)) for t in texts]  # 每段文字：词 → 出现次数
        self.lengths = [sum(d.values()) for d in self.docs]  # 每段文字有几个词
        self.avgdl = sum(self.lengths) / len(self.docs)
        self.df = Counter(term for d in self.docs for term in d)  # 每个词出现在几段文字里

    def idf(self, term):
        n, df = len(self.docs), self.df[term]
        return math.log((n - df + 0.5) / (df + 0.5) + 1)

    def term_score(self, term, i):
        """一个词对第 i 段文字的得分贡献：IDF × 词频的饱和函数（文字越长，打的折扣越大）。"""
        tf, dl = self.docs[i][term], self.lengths[i]
        return self.idf(term) * tf * (K1 + 1) / (tf + K1 * (1 - B + B * dl / self.avgdl))
```

`Counter` 是 Python 标准库里的计数器，统计每个词出现的次数，所以 `self.docs[i][term]` 就是词频 $f(t, D)$。统计 `df` 时，遍历每段文字的 `Counter` 拿到的是不重复的词，一个词在一段文字里出现再多次也只算一次，所以 `self.df[term]` 就是“出现在几段文字里”，即 $\text{df}(t)$。`scores` 方法（省略）对问题里的每个词调用 `term_score`，再按法条加总。这个脚本只用到 jieba，不需要 Ollama。运行 `uv run python code/C4/09_bm25.py`：

```text
== 1. 分词：问题和条文都先切成词 ==
哪一条规定了百分之三百的工资报酬？ → 一条 / 哪一条 / 规定 / 了 / 百分 / 之三 / 百分之 / 百分之三 / 百 / 的 / 工资 / 报酬 / ？
周末加班没有调休，加班费怎么算？ → 周末 / 加班 / 没有 / 调休 / ， / 加班 / 班费 / 加班费 / 怎么 / 算 / ？
141 条法条，平均每条 56 个词，一共 1343 个不同的词

== 2. IDF：越少见的词，区分度越高 ==
的     出现在 119 条里，IDF = 0.17
劳动者   出现在  77 条里，IDF = 0.61
工资    出现在  13 条里，IDF = 2.35
补休    出现在   1 条里，IDF = 4.55
百分之三  出现在   1 条里，IDF = 4.55
加班费   出现在   0 条里，IDF = 5.65

== 3. 得分明细：问题里的每个词各贡献多少分 ==
问题：哪一条规定了百分之三百的工资报酬？
 29.14  《中华人民共和国劳动法》第四十四条（115 个词）= 百分 6.00 + 之三 3.09 + 百分之 6.00 + 百分之三 3.09 + 百 3.09 + 的 0.35 + 工资 4.40 + 报酬 3.13
 13.95  《超龄劳动者基本权益保障暂行规定》第十一条（32 个词）= 一条 2.52 + 了 5.64 + 的 0.29 + 工资 2.91 + 报酬 2.59
  8.63  《中华人民共和国劳动法》第九十一条（108 个词）= 一条 1.44 + 规定 0.69 + 的 0.30 + 工资 3.90 + 报酬 2.30

== 4. 口语问法：问题里的词，正确条文里几乎都没有 ==
问题：周末加班没有调休，加班费怎么算？
  正确条文 《中华人民共和国劳动法》第四十四条 排第 60 名，和问题共有的词：['，']
  排第 1 的是 《超龄劳动者基本权益保障暂行规定》第九条
问题：年假没休，公司要怎么补偿？
  正确条文 《职工带薪年休假条例》第五条 排第 17 名，和问题共有的词：['，']
  排第 1 的是 《职工带薪年休假条例》第三条
```

（中文在终端里占两格，表格的列没有完全对齐，本节其他输出也一样。）几点观察：

- **搜索模式切得很细。** “百分之三百”被切成了“百分”“之三”“百分之”“百分之三”“百”好几个词，“加班费”也多切出了“加班”“班费”。这样，问题和条文只要有一部分字对上，就能得分。
- **得分明细很好解释。** 第四十四条得分最高，因为“百分之三”这样的稀有词对上了，“百分”在这一条里出现了 3 次。这是 BM25 的长处：为什么排在前面，一目了然。
- **问题里的虚词会带来噪声。** 第二名《超龄规定》第十一条有 5.64 分来自“了”：法条很少用“了”字，所以它的 IDF 反而很高。常见的对策是去掉停用词，即“的”“了”“吗”这类没有实际意义的词，但停用词表要按语料定，删错了也会伤害检索。
- **口语问题几乎对不上词。** 第 5 题和正确条文共有的词只有一个逗号；“加班”只在《超龄规定》第九条里出现过，于是它排了第一。法条的用词和口语之间的这道鸿沟，BM25 自己跨不过去。

**优点**：逐字对上条号、数字、专有名词，分数可以解释，不需要模型，建索引和检索都很快。**缺点**：认不出同义词和换了说法的表达；结果依赖分词，切错了词就对不上（练习 1）；问题里的虚词会带来噪声。

### 2.2 融合方法一：RRF

RRF（Reciprocal Rank Fusion，倒数排名融合）[^4]只看名次、不看分数：每一路检索里，排第 $r$ 名的条文得 $\frac{1}{k + r}$ 分，各路相加：

$$\text{RRF}(d) = \sum_{i} \frac{1}{k + \text{rank}_i(d)}$$

$\text{rank}_i(d)$ 是条文 $d$ 在第 $i$ 路里的名次；没进这一路结果的，这一路就不加分。$k$ 是一个常数，原论文用 60，Milvus 的默认值也是 60，文档建议在 10 到 100 之间调[^5]。$k$ 越大，第 1 名和第 10 名的得分差距越小；$k$ 越小，越看重排在最前面的结果。比如 $k = 60$ 时，第 1 名得 $\frac{1}{61} \approx 0.0164$，第 10 名得 $\frac{1}{70} \approx 0.0143$，差距不大，所以两路都排得比较靠前的条文，总分会明显领先。

[09_fusion.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/09_fusion.py) 中的实现：

```python
def rrf(ranked_lists, k=RRF_K):
    """RRF：每一路里排第 r 名的文档得 1/(k + r) 分，各路相加，按总分从高到低排。"""
    fused = defaultdict(float)
    for ranked in ranked_lists:
        for r, doc in enumerate(ranked, start=1):
            fused[doc] += 1 / (k + r)
    return sorted(fused, key=fused.get, reverse=True), fused
```

`ranked_lists` 是每一路的结果，即按分数从高到低排好的条文下标；脚本让每一路各取前 20 名参与融合（`TOP_N = 20`），BM25 一个词都没对上的条文不算。这个脚本要调用 bge-m3 计算向量，需要 Ollama 在运行。运行 `uv run python code/C4/09_fusion.py`，第 3 部分展示了第 5 题的计算过程：

```text
== 3. RRF 的计算过程：第 5 题 ==
问题：周末加班没有调休，加班费怎么算？
0.0328 = 1/(60+1) + 1/(60+1) 《超龄劳动者基本权益保障暂行规定》第九条（BM25 第 1 名、向量 第 1 名）
0.0295 = 1/(60+11) + 1/(60+5) 《职工带薪年休假条例》第五条（BM25 第 11 名、向量 第 5 名）
0.0272 = 1/(60+9) + 1/(60+19) 《职工带薪年休假条例》第一条（BM25 第 9 名、向量 第 19 名）
0.0161 = 1/(60+2)          《中华人民共和国劳动法》第三十三条（BM25 第 2 名）
0.0161 = 1/(60+2)          《中华人民共和国劳动法》第四十四条（向量 第 2 名）  ← 正确条文
```

正确条文在向量这一路排第 2 名，但 BM25 的前 20 名里没有它，只得到 $\frac{1}{62} \approx 0.0161$ 分；《年休假条例》第五条在两路都排在中间（第 11 名、第 5 名），两份分数一加，反而领先。这就是 RRF 的特点：**它奖励“两路都认可”的结果。** 多数时候这是对的，但当一路完全失灵时（这里 BM25 根本对不上词），它会把另一路的正确判断拉下去。

**优点**：不用管各路分数的尺度，名次天然可比；只有一个参数 $k$，默认值通常就能用；实现简单，Milvus 等系统都内置。**缺点**：丢掉了分数里的信息，第 1 名领先一大截和只领先一点，在 RRF 看来一样；偏向两路都沾边的结果。

### 2.3 融合方法二：加权

另一种做法保留分数：先把每一路的分数缩放到 0 到 1，再按权重相加。缩放用最小–最大归一化，即每一路前 20 名里最高的记 1、最低的记 0，中间按比例换算：

$$\tilde{s}(d) = \frac{s(d) - s_{\min}}{s_{\max} - s_{\min}}, \qquad \text{加权}(d) = w \cdot \tilde{s}_{\text{BM25}}(d) + (1 - w) \cdot \tilde{s}_{\text{向量}}(d)$$

$w$ 是 BM25 的权重。仍以第 5 题为例：正确条文在向量这一路的余弦相似度是 0.596，排第 1 的条文是 0.605（第三章第一节 3.3 节的输出），两者几乎一样高，缩放后它的向量分接近 1；而《年休假条例》第五条在两路都排在中间，缩放后两路的分数都不高。所以加权融合把正确条文排在第 2 名，RRF 排在第 5 名。代码如下：

```python
def weighted(score_lists, weights):
    """加权融合：每一路的前 N 名先把分数缩放到 0–1（最高 1，最低 0），再按权重相加；没进某一路前 N 名的记 0 分。"""
    fused = defaultdict(float)
    for scores, w in zip(score_lists, weights):
        ranked = top(scores)
        if not ranked:  # 这一路一条结果也没有（比如 BM25 一个词都没对上）
            continue
        lo, hi = scores[ranked[-1]], scores[ranked[0]]
        for doc in ranked:
            fused[doc] += w * ((scores[doc] - lo) / (hi - lo) if hi > lo else 1.0)  # 分数全都相同时，都记 1
    return sorted(fused, key=fused.get, reverse=True)
```

`top` 是同一个文件里的函数，返回分数最高的前 20 个下标，0 分的不算。`lo` 和 `hi` 就是公式里的 $s_{\min}$ 和 $s_{\max}$。有两种边界情况要单独处理：某一路一条结果也没有时，直接跳过这一路；这一路的分数全都相同时，`hi - lo` 为 0，不能做除法，就都记 1 分。本节两路各占一半，`weights` 是 `[0.5, 0.5]`。

**优点**：保留了分数差距，一路很有把握的结果不会被埋没。**缺点**：要选归一化方式和权重；分数分布换了（换模型、换语料、问题变长），权重可能就不合适了。Milvus 也内置了加权融合，但它的归一化方式和这里不同，文档说明一般用 arctan 函数把各路分数映射到 0 到 1 之间[^6]，所以结果不会和手写版完全一样。

## 三、对比与选型

`09_fusion.py` 的第 2 部分汇总了 24 个问题的结果。每格三个数依次是：正确条文排第 1 名的题数、进入前 3 名的题数、MRR。MRR（Mean Reciprocal Rank，平均倒数排名）是每题“1 ÷ 正确条文的名次”的平均值：排第 1 名得 1 分，第 2 名得 0.5 分，第 5 名得 0.2 分，没找到得 0 分，越接近 1 越好。第六章会系统地讲这些评估指标。

```text
== 2. 汇总：第 1 名命中数 / 前 3 名命中数 / MRR ==
方法        口语 16 题          原文措辞或条号 8 题      全部 24 题
BM25      9 / 12 / 0.687        7 /  8 / 0.938     16 / 20 / 0.771
向量       12 / 16 / 0.875        5 /  6 / 0.726     17 / 22 / 0.825
RRF      13 / 14 / 0.861        6 /  8 / 0.854     19 / 22 / 0.859
加权       12 / 15 / 0.846        7 /  8 / 0.917     19 / 23 / 0.869
```

可以读出四点：

1. **两路各有专长。** 口语问题上，向量检索的 MRR 是 0.875，BM25 只有 0.687；原文措辞或条号问题上正好反过来，BM25 是 0.938，向量检索只有 0.726。
2. **融合后整体最好，但不是每一组都最好。** 全部 24 题中，两种融合方法的第 1 名命中都是 19 题，比任何一路都多。但口语组里，RRF 的前 3 名命中从向量检索的 16 题降到了 14 题，就是第 5、15 题被拉下去了。
3. **RRF 和加权差不多。** 24 题里只差一两题，题目这么少，这点差距说明不了谁更好。
4. **有的问题，融合也解决不了。** 第 17 题“劳动法第四十四条规定了什么？”，两种融合都没把正确条文排到第 1 名：条文正文里没有“劳动法”三个字，法规名只存在元数据里。这类问题更适合用第四章第四节的“条号直达”，直接按法规名和条号取原文。

| 方法 | 擅长 | 不擅长 | 要调的参数 |
|---|---|---|---|
| BM25 | 条号、数字、专有名词、照抄原文 | 同义词、口语和法条用词不同 | 分词方式、$k_1$、$b$、停用词 |
| 向量检索 | 换了说法的口语问题 | 条号、数字这类要逐字对上的信息 | 嵌入模型 |
| RRF 融合 | 不用管分数尺度，通常稳定 | 一路完全失灵时，会拖累另一路 | $k$，每一路取几条 |
| 加权融合 | 保留分数差距 | 要选归一化方式、调权重 | 权重，每一路取几条 |

选型的建议：

- **先用向量检索，建立基线。** 用评测集测出它的表现，作为后续改动的对照。
- **问题里常有条号、数字、专有名词，或者领域术语嵌入模型不熟时，加上 BM25。** 融合方法先用 RRF：不用调分数尺度，Milvus 内置，默认参数通常就能用。
- **评测题足够多时，再考虑加权并调权重。** 只有几十道题时，调出来的“最佳权重”很可能只是碰巧适合这几道题（练习 3）。
- **每一步都要用评测集对照。** 融合可能让某些问题变差，只看整体平均数会漏掉。

本项目采用 Milvus 里的“稠密向量 + BM25”两路检索，用 RRF 融合，第八章第三、四节会实现。被融合拉下去的正确条文，下一节用重排序找回来。

## 四、代码实践：在 Milvus 中做混合检索

手写版帮助理解原理，实际项目用 Milvus 内置的全文检索：写入时 Milvus 自己分词、计算 BM25 需要的统计量，检索时一次调用就完成两路检索和融合。[09_milvus_hybrid.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/09_milvus_hybrid.py) 在 `data/C4/hybrid.db` 里建一个新集合，再逐题核对 Milvus 的结果和手写版是否一致。这个数据库只存放本节的示例数据，脚本每次运行都会先删掉它再重建。

### 4.1 第一步：建集合

```python
def create_collection(client):
    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=200)
    schema.add_field("text", DataType.VARCHAR, max_length=4000, enable_analyzer=True,
                     analyzer_params={"tokenizer": "jieba"})  # 写入时用 jieba 分词，供 BM25 使用
    schema.add_field("dense", DataType.FLOAT_VECTOR, dim=1024)
    schema.add_field("sparse", DataType.SPARSE_FLOAT_VECTOR)  # 由下面的 BM25 函数自动生成，不用自己写入
    schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25,
                                 input_field_names=["text"], output_field_names=["sparse"]))
    index_params = client.prepare_index_params()
    index_params.add_index(field_name="dense", index_type="FLAT", metric_type="COSINE")
    index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX", metric_type="BM25")
    client.create_collection(COLLECTION, schema=schema, index_params=index_params)
```

和第三章第三节相比，多了三样东西[^7]：

- **`text` 字段打开了分词器**（`enable_analyzer=True`），分词器用 jieba。Milvus Lite 调用的就是本节安装的 jieba 包，默认用搜索模式，和手写版相同[^3]。
- **一个稀疏向量字段 `sparse`。** BM25 的结果可以看作一个很长的向量：每个可能出现的词占一维，大部分维都是 0，只有条文里出现过的词那几维有值，所以叫稀疏向量。相对地，bge-m3 的 1024 维每一维都有值，叫稠密向量。
- **一个 BM25 函数**，规定从 `text` 生成 `sparse`。写入时只要提供 `text` 和 `dense`，`sparse` 由 Milvus 自动算出。`sparse` 字段的索引类型是 `SPARSE_INVERTED_INDEX`（倒排索引，第三章第二节讲过这个名字的由来），度量方式是 `BM25`。

### 4.2 第二步：全文检索

BM25 这一路检索时，直接把问题原文传给 `data`，`anns_field` 指定在 `sparse` 字段上检索，Milvus 会用同样的分词器处理问题：

```python
    hits = client.search(COLLECTION, data=[question], anns_field="sparse", limit=3, output_fields=["id"])[0]
```

运行 `uv run python code/C4/09_milvus_hybrid.py`，第 1 部分输出：

```text
== 1. Milvus 的 BM25 全文检索 ==
问题：哪一条规定了百分之三百的工资报酬？
  -29.14  《中华人民共和国劳动法》第四十四条
  -13.95  《超龄劳动者基本权益保障暂行规定》第十一条
  -8.63  《中华人民共和国劳动法》第九十一条
```

三条结果和分数与手写版（2.1 节第 3 部分）完全一样，只是多了一个负号。Milvus 文档说，BM25 的得分是各个匹配词得分之和，按得分从高到低返回[^8]，也就是正数、越大越相关。Milvus Lite 3.2.2 内部按同一个规则给所有检索结果排序：数值越小越靠前。L2 距离本来就是越小越相似；余弦相似度、BM25 这类越大越相似的分数，它在内部取负号后再排序。普通检索时，BM25 的结果没有把符号换回来，就带着负号返回了[^3]。所以在 Milvus Lite 里，BM25 分数越小越相关。这是 Milvus Lite 的实现细节，按 Milvus 文档，BM25 得分是正数、越大越相关。要用分数做阈值时，先确认所用版本的符号；RRF 只看名次，不受影响。

### 4.3 第三步：混合检索

`hybrid_search` 一次完成两路检索和融合。每一路是一个 `AnnSearchRequest`，融合方法用一个 RRF 函数指定[^5]：

```python
RRF = Function(name="rrf", input_field_names=[], function_type=FunctionType.RERANK,
               params={"reranker": "rrf", "k": fusion.RRF_K})
```

```python
def hybrid_search(client, question, vector, limit):
    """两路各取前 TOP_N 名，用 RRF 融合。BM25 这一路直接传问题原文，Milvus 自己分词。"""
    requests = [AnnSearchRequest(data=[question], anns_field="sparse", param={}, limit=fusion.TOP_N),
                AnnSearchRequest(data=[vector], anns_field="dense", param={}, limit=fusion.TOP_N)]
    return client.hybrid_search(COLLECTION, requests, ranker=RRF, limit=limit, output_fields=["id"])[0]
```

`fusion` 是 `09_fusion.py`，`RRF_K` 是 60，`TOP_N` 是 20，和手写版的设置相同。`data` 里放什么，由 `anns_field` 指定的字段决定：稠密向量字段放向量，BM25 函数生成的稀疏字段放问题原文。每个 `AnnSearchRequest` 的 `limit` 是这一路取几条，`hybrid_search` 的 `limit` 是融合后返回几条[^9]。第 2、3 部分的输出：

```text
== 2. 和手写版核对（24 个问题）==
BM25 前 20 名与手写版完全相同：24/24
混合检索前 3 名的分数与手写 RRF 完全相同：24/24
混合检索 第 1 名命中数 / 前 3 名命中数 / MRR：19 / 22 / 0.859

== 3. 混合检索的结果 ==
问题：周末加班没有调休，加班费怎么算？
  0.0328  《超龄劳动者基本权益保障暂行规定》第九条
  0.0295  《职工带薪年休假条例》第五条
  0.0272  《职工带薪年休假条例》第一条
问题：第七十九条讲的是什么？
  0.0318  《中华人民共和国劳动法》第七十一条
  0.0313  《中华人民共和国劳动法》第七十六条
  0.0309  《中华人民共和国劳动法》第七十九条  ← 正确条文
```

24 个问题上，Milvus 的结果和手写版完全一致，汇总指标也和第三部分 RRF 那一行相同。比较时看的是分数而不是条文顺序，因为分数完全相同的两条，两边排列的先后可能不同。

写这段核对代码时，还发现了一处容易忽略的差别：Milvus 的 BM25 只返回至少对上一个词的条文，不会凑满 20 条；手写版最初把 0 分的条文也算进了前 20 名，让它们在 RRF 里白拿了分。现在 `09_fusion.py` 的 `top` 函数已经去掉了 0 分的条文，和 Milvus 的做法一致。

### 4.4 第四步：在 LangChain 中使用

LangChain 的 Milvus 向量库也支持这种双路结构。[09_langchain_hybrid.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/09_langchain_hybrid.py) 在同一个数据库里建一个集合：

```python
    vector_store = Milvus.from_documents(
        chunks,
        embeddings,
        builtin_function=BM25BuiltInFunction(analyzer_params={"tokenizer": "jieba"}),  # 由 Milvus 分词、算 BM25
        vector_field=["dense", "sparse"],  # 第一个字段放 embeddings 生成的向量，第二个放 BM25 函数的输出
        index_params=[{"index_type": "FLAT", "metric_type": "COSINE"},
                      {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "BM25"}],
        # 检索参数也要写明：不写时，稀疏字段默认用 {"metric_type": "IP", "params": {"drop_ratio_build": 0.2}}，Milvus Lite 会报错
        search_params=[{"metric_type": "COSINE", "params": {}}, {"metric_type": "BM25", "params": {}}],
        metadata_schema={"chapter": {"dtype": DataType.VARCHAR, "kwargs": {"max_length": 500, "nullable": True}}},
        collection_name="laws_langchain_hybrid",
        connection_args={"uri": str(milvus_hybrid.DB)},
        drop_old=True,
    )
```

```python
        docs = vector_store.similarity_search(question, k=3, fetch_k=fusion.TOP_N, reranker=milvus_hybrid.RRF)
```

`embeddings` 是第三章第三节写好的 `OpenAIEmbeddings`；`metadata_schema` 的原因也和那一节相同：有 34 条法条的 `chapter` 是 `None`，要声明为允许为空。向量库有两个向量字段，`similarity_search` 就自动走混合检索：对 `dense` 字段，先用 `embeddings` 把问题变成向量；对 `sparse` 字段，直接传问题原文，和 4.3 节手写的两个 `AnnSearchRequest` 一样，最后用 `reranker` 融合。和 pymilvus 的写法相比，有三处要注意：

- **`search_params` 要写明。** 不写时，`langchain-milvus` 0.4.0 按索引类型给稀疏字段套用默认的检索参数 `{"metric_type": "IP", "params": {"drop_ratio_build": 0.2}}`[^10]。度量方式不对；`drop_ratio_build` 是建索引时丢掉的小权重值的比例，用精度换速度，Milvus Lite 也不支持，检索时会报错：`MilvusException: (code=6, message=field 'sparse': only drop_ratio_build=0 is supported)`。
- **`fetch_k` 是每一路取几条**，相当于 4.3 节每个 `AnnSearchRequest` 的 `limit`。它默认只有 4[^10]，这里改成和手写版相同的 20；`k=3` 则是融合后返回几条。
- **`reranker` 传融合函数**，就是 4.3 节的 `RRF`。旧写法 `ranker_type="rrf"` 在源码里已被标为弃用[^10]。

运行 `uv run python code/C4/09_langchain_hybrid.py`，结果和 4.3 节相同：

```text
问题：周末加班没有调休，加班费怎么算？
  《超龄劳动者基本权益保障暂行规定》第九条
  《职工带薪年休假条例》第五条
  《职工带薪年休假条例》第一条
问题：第七十九条讲的是什么？
  《中华人民共和国劳动法》第七十一条
  《中华人民共和国劳动法》第七十六条
  《中华人民共和国劳动法》第七十九条
```


## 练习

1. **观察**：jieba 有两种常用的分词方式：精确模式（`jieba.cut`）把句子切成不重叠的词；搜索模式（`jieba.cut_for_search`）再把长词里的短词切出来。先猜一猜：把 `09_bm25.py` 的 `tokenize` 换成精确模式，BM25 和 RRF 的结果会变好还是变差？参考答案 [work_09_tokenize_mode.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/work_09_tokenize_mode.py) 在 24 个问题上比较两种模式。

   <details>
   <summary>作者运行的结果（做完再看）</summary>

   运行 `uv run python code/C4/work_09_tokenize_mode.py`：

   ```text
   精确模式：第七十九 / 条讲 / 的 / 是 / 什么 / ？
   搜索模式：第七 / 七十 / 十九 / 第七十 / 七十九 / 第七十九 / 条讲 / 的 / 是 / 什么 / ？
   精确模式：公司 / 可以 / 用 / 购物 / 卡 / 代替 / 工资 / 发放 / 吗 / ？
   搜索模式：公司 / 可以 / 用 / 购物 / 卡 / 代替 / 工资 / 发放 / 吗 / ？

   分词方式  方法    第 1 名命中数 / 前 3 名命中数 / MRR（全部 24 题）
   搜索模式  BM25           16 / 20 / 0.771
   搜索模式  RRF            19 / 22 / 0.859
             BM25 逐题名次：[1, 1, 1, 2, 60, 4, 1, 6, 1, 1, 1, 1, 1, 2, 17, 2, 2, 1, 1, 1, 1, 1, 1, 1]
   精确模式  BM25           16 / 21 / 0.763
   精确模式  RRF            20 / 22 / 0.891
             BM25 逐题名次：[1, 1, 2, 1, 67, 3, 1, 3, 1, 1, 1, 1, 1, 2, 27, 1, 4, 3, 1, 1, 1, 1, 1, 1]
   ```

   两种模式各有胜负。精确模式把“第七十九条讲”切成了“第七十九 / 条讲”：“条讲”是 jieba 认错的词，所以第 18 题的 BM25 只排第 3 名；搜索模式多切出了“七十九”等短词，排到第 1 名。可是第 8 题（购物卡）正好相反：问题的切法两种模式一样，名次却从第 3 名掉到第 6 名，因为条文的切法变了，每条的词数、每个词出现在几条里也跟着变了。分词同时影响问题和条文两边。

   总的来看，精确模式下 RRF 多对了 1 题，24 道题上这点差距说明不了什么。分词方式没有放之四海而皆准的答案，要用自己的评测集来比较；Milvus 默认用搜索模式，本项目沿用默认设置。

   </details>

2. **解释**：第 5 题的正确条文在向量检索中排第 2 名，RRF 融合后掉到第 5 名，加权融合后仍是第 2 名。结合 2.2 节的计算过程说明原因。要让它回到前面，有哪些办法？

   <details>
   <summary>参考答案</summary>

   RRF 只看名次。正确条文只出现在向量这一路，得 $\frac{1}{60+2} \approx 0.0161$ 分；《年休假条例》第五条在两路分别排第 11 名和第 5 名，得 $\frac{1}{71} + \frac{1}{65} \approx 0.0295$ 分，几乎是它的两倍。BM25 这一路对这道题完全失灵（正确条文排第 60 名），它排在前面的条文本来就不可靠，可 RRF 不知道这一点，照样给它们加分。

   加权融合看分数：正确条文的余弦相似度（0.596）和向量这一路的第 1 名（0.605）几乎一样高，缩放后接近满分，所以排名基本保住了。

   让它回到前面，有几种办法：调大向量这一路的权重（练习 3），但这样也会削弱 BM25 擅长的那类问题，练习 3 的表格里，BM25 的权重越小，原文措辞组的 MRR 越低；在检索之前改写问题，把“加班费”“周末”改写成法条的说法“工资报酬”“休息日”，让 BM25 也能对上词（第四章第三节）；或者在融合之后加一步重排序，用一个更精细的模型把问题和每条候选逐一比较，重新排序（下一节）。

   </details>

3. **修改**：加权融合中，BM25 的权重 $w$ 取多少最好？把 $w$ 从 0 到 1、每次加 0.1，在 24 个问题上分别统计，看哪个取值最好，再想一想：这个“最佳权重”可信吗？参考答案 [work_09_weight_sweep.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C4/work_09_weight_sweep.py)。

   <details>
   <summary>参考答案（做完再看）</summary>

   核心是一个循环，对每个 $w$ 调用 2.3 节的 `weighted`，向量的权重是 $1 - w$：

   ```python
       for w in np.round(np.arange(0, 1.01, 0.1), 1):
           ranks = [fusion.rank_in(fusion.weighted([lex[q], dense[q]], [w, 1 - w]), g) for q, g in enumerate(golds)]
   ```

   运行 `uv run python code/C4/work_09_weight_sweep.py`：

   ```text
   BM25 的权重  口语 16 题          原文措辞或条号 8 题    全部 24 题
        0.0     12 / 16 / 0.875      5 /  6 / 0.726   17 / 22 / 0.825
        0.1     12 / 16 / 0.875      6 /  6 / 0.791   18 / 22 / 0.847
        0.2     13 / 16 / 0.896      6 /  6 / 0.796   19 / 22 / 0.862
        0.3     13 / 15 / 0.880      6 /  7 / 0.838   19 / 22 / 0.866
        0.4     12 / 15 / 0.846      6 /  7 / 0.844   18 / 22 / 0.845
        0.5     12 / 15 / 0.846      7 /  8 / 0.917   19 / 23 / 0.869
        0.6     12 / 15 / 0.839      7 /  8 / 0.917   19 / 23 / 0.865
        0.7     11 / 15 / 0.808      7 /  8 / 0.917   18 / 23 / 0.844
        0.8     10 / 14 / 0.750      7 /  8 / 0.938   17 / 22 / 0.813
        0.9     10 / 13 / 0.745      7 /  8 / 0.938   17 / 21 / 0.809
        1.0      9 / 12 / 0.689      7 /  8 / 0.938   16 / 20 / 0.772
   ```

   $w = 0$ 就是只用向量检索，$w = 1$ 基本就是只用 BM25。两者和 2.1 节的单路结果略有出入，因为加权融合只看两路的前 20 名，前 20 名之外的条文都记 0 分，彼此并列。看全部 24 题，$w = 0.5$ 的 MRR 最高，是 0.869；但口语组最好的是 $w = 0.2$，原文措辞组最好的是 $w = 0.8$ 以上。$w$ 在 0.2 到 0.6 之间时，整体 MRR 都在 0.845 到 0.869 之间，差别只相当于一两道题。

   所以这个“最佳权重”不太可信：它取决于两组问题各占多少，换一批问题，最佳值就会移动。只有几十道题时，与其精确调权重，不如选一个各组都不太差的区间里的值，或者直接用不需要调权重的 RRF。要调权重，先像第六章那样准备足够多、能代表真实问法的评测题。

   </details>

## 小结与下一节

- BM25 按关键词打分：词越稀有权重越高，出现次数的作用会饱和，长文本打折扣。它擅长条号、数字和照抄的原话，但跨不过口语和法条用词之间的鸿沟，结果还依赖分词。
- 向量检索和 BM25 失败在不同类型的问题上，所以要两路一起用，再把结果融合。两路的分数尺度不同，不能直接比较：RRF 只看名次，加权融合先缩放分数再按权重相加。
- 在 24 个问题上，两种融合方法排第 1 名的都是 19 题，比任何一路都多；但融合也会把一路排在前面的正确条文拉下去，而且题目太少时，调出来的权重并不可靠。
- Milvus 内置 BM25 全文检索：给文本字段打开分词器，再用一个 BM25 函数生成稀疏向量；`hybrid_search` 一次完成两路检索和 RRF 融合，结果和手写版一致。Milvus Lite 返回的 BM25 分数带负号。

混合检索解决了“找得到”的问题，但正确条文常常排在第 2 到第 5 名，还没排到最前面。下一节《重排序：两阶段检索》在检索之后再加一步：用重排模型把问题和每条候选放在一起，逐一判断相关程度，重新排序。

## 参考资料

[^1]: Robertson & Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond*. Foundations and Trends in Information Retrieval, 2009. DOI: 10.1561/1500000019 ；Elasticsearch 文档：Similarity settings（BM25 是默认的相似度算法）. https://www.elastic.co/docs/reference/elasticsearch/index-settings/similarity
[^2]: jieba 项目说明（精确模式、全模式、搜索引擎模式；搜索引擎模式“在精确模式的基础上，对长词再次切分，提高召回率”）. https://github.com/fxsjy/jieba
[^3]: milvus-lite 源码（v3.2.2）：`milvus_lite/analyzer/jieba_analyzer.py`（jieba 分词默认用搜索模式 `cut_for_search`，去掉空白、转小写）；`milvus_lite/index/sparse_inverted.py`（BM25 公式，IDF 为 `log((N - df + 0.5) / (df + 0.5) + 1)`，k1 默认 1.5，b 默认 0.75）；`milvus_lite/adapter/grpc/function_chain.py`（BM25 的距离取负号后才是得分）. https://github.com/milvus-io/milvus-lite
[^4]: Cormack, Clarke, Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*. SIGIR 2009. https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
[^5]: Milvus 文档：RRF Ranker（公式 Σ 1/(k + rank_i(d))；k 默认 60，取值范围 (0, 16384)，建议在 10 到 100 之间；用 `Function` 指定，`reranker` 为 `rrf`）. https://milvus.io/docs/rrf-ranker.md
[^6]: Milvus 文档：Weighted Ranker（各路分数尺度不同，先归一化再加权；一般用 arctan 函数把分数映射到 0 到 1）. https://milvus.io/docs/weighted-ranker.md
[^7]: Milvus 文档：Full Text Search（文本字段要设置 `enable_analyzer=True`；BM25 函数把文本转换成稀疏向量；索引类型 `SPARSE_INVERTED_INDEX`，度量方式 `BM25`）. https://milvus.io/docs/full-text-search.md ；Jieba 分词器：https://milvus.io/docs/jieba-tokenizer.md
[^8]: Milvus 文档：BM25 Function（文档得分是所有匹配的查询词得分之和，按得分从高到低返回前 K 个）. https://milvus.io/docs/bm25-function.md
[^9]: Milvus 文档：Multi-Vector Hybrid Search（每一路用一个 `AnnSearchRequest` 描述，`hybrid_search` 融合多路结果）. https://milvus.io/docs/multi-vector-search.md
[^10]: langchain-milvus 源码（v0.4.0）`langchain_milvus/vectorstores/milvus.py`：`SPARSE_INVERTED_INDEX` 的默认检索参数为 `{"metric_type": "IP", "params": {"drop_ratio_build": 0.2}}`；混合检索的 `fetch_k` 默认为 4；`ranker_type`、`ranker_params` 已不推荐，改用 `reranker`. https://github.com/langchain-ai/langchain-milvus ；`drop_ratio_build` 的含义（建索引时排除最小那部分数值的比例，在效率和精度之间取舍）见 Milvus 文档 Sparse Vector：https://milvus.io/docs/sparse_vector.md
