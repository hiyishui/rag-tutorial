# 第二节 环境准备与手写最小 RAG

上一节的“检索”是人工完成的：我们挑出两条法条，直接交给模型。本节把这一步交给程序：先把本地环境搭完整，再用 100 行 Python 写一个最小 RAG，把 3 份法规按“条”切成 141 块，用嵌入模型把每块变成向量，按余弦相似度找出与问题最相关的 3 条，交给大模型作答。顺带避开本地部署最容易踩的一个坑：Ollama 的上下文窗口（模型一次能读入的最大 token 数，上一节讲过）默认只有 4096 个 token，超长的提示词会被悄悄截掉一大半，而且不报任何错。

按步骤操作大约需要 30 分钟，不含下载模型的时间。

## 一、最小 RAG 是什么、适合做什么

**最小 RAG 就是用最少的代码把 RAG 的四步串起来：切分 → 向量化 → 检索 → 生成，不借助任何 RAG 框架或向量数据库。** 本节只依赖两个库：`openai`（调用模型）和 `numpy`（计算向量）。

同一件事有三种做法，本课都会讲：

| 做法 | 依赖 | 适合 | 本课在哪讲 |
|---|---|---|---|
| 手写 | `openai`、`numpy` | 理解原理；几百到几千块的小知识库 | 本节 |
| LangChain | LangChain 系列包 | 用现成组件快速搭建，方便替换模型和向量库 | 第一章第三节 |
| 向量数据库 | Milvus 等 | 数据量大，需要持久化（存到磁盘、重启不丢）、按条件过滤、多人同时访问 | 第三章第三节 |

本节的四步恰好对应综合项目的四个核心模块，后面各章逐个深入：

| 步骤 | 本节的做法 | 综合项目中的模块 | 详细讲解 |
|---|---|---|---|
| 加载与切分 | 按“第X条”切块 | 数据准备 | 第二章 |
| 向量化 | 用 `bge-m3` 把 141 块一次算完，存在内存里 | 索引构建 | 第三章 |
| 检索 | 用 numpy 计算余弦相似度，取前 3 条 | 检索 | 第三、四章 |
| 增强与生成 | 拼成提示词，要求注明出处 | 生成 | 第五章 |

> 为什么不直接用关键词查找？把问题里的词拿去法条里搜，不是更简单吗？

试一下就知道。`02_keyword_search.py` 把三份法规切成 141 条，然后用口语说法和法条里的正式说法分别搜索。运行 `uv run python code/C1/02_keyword_search.py`，输出如下：

```text
【建库】3 份法规，共 141 条
【关键词：加班费】命中 0 条 
【关键词：年假】命中 0 条 
【关键词：返聘】命中 0 条 
【关键词：延长工作时间】命中 6 条 《中华人民共和国劳动法》第四十一条、《中华人民共和国劳动法》第四十二条、《中华人民共和国劳动法》第四十四条 ……
【关键词：年休假】命中 8 条 《中华人民共和国劳动法》第四十五条、《职工带薪年休假条例》第二条、《职工带薪年休假条例》第三条 ……
【关键词：超过法定退休年龄】命中 2 条 《超龄劳动者基本权益保障暂行规定》第一条、《超龄劳动者基本权益保障暂行规定》第二条
```

用户说“加班费”“年假”“返聘”，法条写的是“延长工作时间……工资报酬”“年休假”“超过法定退休年龄的劳动者”。“年假”甚至不是“年休假”的子串，字面匹配一条都找不到。嵌入模型按“意思”而不是按字面比较，能跨过这道鸿沟，这正是本节要做的。

关键词查找并非没用：用户直接问“第四十四条”或者输入“工资报酬”这类正式说法时，它又准又快。第四章会把两种检索结合起来使用。

> [本节完整代码：关键词查找](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/02_keyword_search.py)

## 二、环境准备

### 2.1 安装 uv 和 Ollama

- **uv**：管理 Python 版本和依赖的工具，按官方文档安装[^1]。
- **Ollama**：在本机运行大模型的工具，从官网下载安装[^2]。

装好后检查版本：

```bash
uv --version
ollama --version
```

本节验证时的输出：

```text
uv 0.13.9 (6b2d39dcc 2026-11-17 aarch64-apple-darwin)
ollama version is 0.40.18
```

### 2.2 下载模型

```bash
ollama pull qwen3:8b     # 生成模型
ollama pull bge-m3       # 嵌入模型
ollama list              # 列出本机已下载的模型
```

`ollama list` 的输出中应该能看到这两行（节选）：

```text
qwen3:8b                              500a1f067a9f    5.2 GB    11 hours ago
bge-m3:latest                         790764642607    1.2 GB    5 days ago
```

`ollama list` 能正常输出，也说明 Ollama 服务在运行；如果提示连接不上，先打开 Ollama 应用，或在终端执行 `ollama serve`。

### 2.3 安装依赖、配置 `.env`

在项目根目录 `rag-tutorial/` 下执行：

```bash
uv sync                  # 按 pyproject.toml 和 uv.lock 安装依赖：openai、python-dotenv、numpy
cp .env.example .env     # 复制配置模板；.env 已被 .gitignore 忽略，不会被提交
```

`.env` 里的变量决定代码连到哪个模型服务：

| 变量 | 默认值 | 作用 |
|---|---|---|
| `OPENAI_BASE_URL` | `http://localhost:11434/v1` | 生成服务的地址，默认是 Ollama 的 OpenAI 兼容接口 |
| `OPENAI_API_KEY` | `ollama` | 密钥。Ollama 不检查密钥，但 `openai` SDK 要求必须传一个非空值，官方示例的注释是“required but ignored”[^3] |
| `MODEL_NAME` | `qwen3:8b` | 生成模型 |
| `REASONING_EFFORT` | `none` | 关闭 qwen3 的思考模式；所用服务不支持这个参数时留空 |
| `EMBEDDING_BASE_URL`、`EMBEDDING_API_KEY` | 空 | 嵌入服务的地址和密钥，留空时沿用上面两项 |
| `EMBEDDING_MODEL` | `bge-m3` | 嵌入模型 |

生成和嵌入的配置分成两组，是为了让两者可以来自不同的服务。比如你想用的云端服务不提供嵌入接口，就可以生成走云端、嵌入仍走本机 Ollama：

```bash
OPENAI_BASE_URL=<服务商提供的 OpenAI 兼容地址>
OPENAI_API_KEY=<你的密钥>
MODEL_NAME=<服务商的模型名>
REASONING_EFFORT=                              # 服务不支持时留空
EMBEDDING_BASE_URL=http://localhost:11434/v1   # 嵌入仍用本机 Ollama
EMBEDDING_API_KEY=ollama
EMBEDDING_MODEL=bge-m3
```

> 本教程的代码只在本机 Ollama 上验证过，上面的云端配置只是写法示例，没有实测。

本节代码在以下环境验证：Python 3.12、`openai==3.60.0`、`python-dotenv==1.2.4`、`numpy==2.5.5`、uv 0.13.9、Ollama 0.40.18，模型为 `qwen3:8b` 和 `bge-m3`。

### 2.4 把上下文窗口调大

这一步最容易被忽略，后果却最隐蔽。

Ollama 按显存大小决定默认的上下文窗口：显存不足 24 GiB 时是 4k，24–48 GiB 时是 32k，48 GiB 以上是 256k[^4]。先让模型处理一次请求，再用 `ollama ps` 查看。本机是 Apple M4 Pro，24 GB 统一内存（CPU 和 GPU 共用同一块内存），结果是 4096：

```text
NAME        ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL
qwen3:8b    500a1f067a9f    5.6 GB    100% GPU     4096       llamacpp    4 minutes from now
```

提示词超过 4096 个 token 时会发生什么？`02_check_env.py` 做了一个实验：把三份法规全文（11968 字）放进提示词，并在开头和结尾各放一个“暗号”，问模型两个暗号分别是什么。在默认设置下运行 `uv run python code/C1/02_check_env.py`，输出如下：

```text
【配置】服务地址 http://localhost:11434/v1；生成模型 qwen3:8b；嵌入模型 bge-m3
【生成模型】0.9 秒，回答：我是通义千问，一个由通义实验室研发的超大规模语言模型，能够进行多轮对话、回答问题
【嵌入模型】得到 2 个向量，每个 1024 维
【上下文窗口】资料 11968 字，模型实际读入 2050 个 token
【上下文窗口】模型回答：资料开头的暗号是：看不到 资料结尾的暗号是：红色火车
【上下文窗口】警告：模型没读到开头的暗号，提示词很可能被截断了，请调大上下文窗口
```

模型只读到了结尾的暗号。单看这一点，也可能是模型自己答错了，所以脚本同时打印了模型实际读入的 token 数：1.2 万字的资料只读入了 2050 个 token，远少于应有的数量，可以断定是被截断了。接口没有报任何错，只有 Ollama 的服务日志留下了记录。macOS 上的日志在 `~/.ollama/logs/server.log`，其他系统的位置见 Ollama 文档[^5]：

```text
time=2026-11-30T10:14:54.551+08:00 level=WARN source=llama_server.go:350 msg="truncating input prompt" limit=2050 prompt=6663 keep=4 new=2050
```

这行日志的意思是：提示词原本有 6663 个 token，超过了窗口，于是被截到 2050 个（`new=2050`），只保留最开头的 4 个 token（`keep=4`）和结尾部分，资料的前三分之二整段丢掉了。放到 RAG 里，就是检索到的资料还没交到模型手里就被丢了一大半，模型却照常作答。

调大窗口有三种方法，任选其一：

1. **用 Ollama 应用的**，在应用的设置里把 Context length 滑块调到 16k 或以上[^4]。
2. **用命令行启动服务的**，启动时设置环境变量：

   ```bash
   OLLAMA_CONTEXT_LENGTH=16384 ollama serve
   ```

3. **只想改某一个模型的**，写一个 Modelfile，即 Ollama 用来描述模型配置的文本文件。基于 `qwen3:8b` 创建一个新模型，再把 `.env` 里的 `MODEL_NAME` 改成新模型名：

   ```bash
   printf 'FROM qwen3:8b\nPARAMETER num_ctx 16384\n' > Modelfile
   ollama create qwen3-8b-16k -f Modelfile
   ```

注意，`OPENAI_BASE_URL` 指向的 OpenAI 兼容接口没有办法在单次请求里指定上下文长度[^3]，只能用上面这些服务端设置。

窗口不是越大越好：它越大，模型占用的内存越多。本机把窗口调到 16384 后，`ollama ps` 显示的占用从 5.6 GB 增加到 7.4 GB：

```text
NAME        ID              SIZE      PROCESSOR    CONTEXT    RUNNER      UNTIL
qwen3:8b    500a1f067a9f    7.4 GB    100% GPU     16384      llamacpp    4 minutes from now
```

本课建议设为 16384。本节的最小 RAG 每次只放 3 条法条，提示词不到 1000 个 token，默认窗口也够用；但后面的多轮对话、智能体都会让提示词迅速变长。

### 2.5 一键检查环境

调大窗口后，再运行一次 `uv run python code/C1/02_check_env.py`：

```text
【配置】服务地址 http://localhost:11435/v1；生成模型 qwen3:8b；嵌入模型 bge-m3
【生成模型】1.1 秒，回答：我是通义千问，一个由通义实验室研发的超大规模语言模型，能够进行多轮对话、回答问题
【嵌入模型】得到 2 个向量，每个 1024 维
【上下文窗口】资料 11968 字，模型实际读入 6663 个 token
【上下文窗口】模型回答：资料开头的暗号是：蓝色鲸鱼 资料结尾的暗号是：红色火车
【上下文窗口】通过：资料首尾都读到了
```

三项都通过，环境就绪。

> 作者用第 2、3 两种方法验证过：输出都是读入 6663 个 token，首尾暗号都答对。上面这段输出来自方法 2，验证时服务开在另一个端口，没有改动本机的全局设置，因此第一行显示的地址与你的会有出入。方法 1 是 Ollama 应用的图形界面设置，没有实测。

> [本节完整代码：环境检查](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/02_check_env.py)

## 三、分步实践：手写最小 RAG

下面逐段讲解 `02_minimal_rag.py`。完整代码共 100 行，开头读取配置的部分与上一节相同，这里略去。

### 3.1 第 1 步：加载与切分

三份法规存在 `data/C1/` 下，格式统一：第 1 行是法规名，第 2 行是题注，从第 3 行起是正文。正文里有章标题（如“第四章　工作时间和休息休假”），也有一条法条分成好几段（款、项）的情况：

```python
ARTICLE = re.compile(r"^(第[一二三四五六七八九十百零]+条)")
HEADING = re.compile(r"^第[一二三四五六七八九十百零]+[章节]")
# ...


def load_chunks() -> list[dict]:
    """第 1 步 加载与切分：每份法规的第 1 行是法规名，第 2 行是题注；从第 3 行起，每条法条切成一块。"""
    chunks = []
    for name in LAWS:
        lines = (DATA / name).read_text(encoding="utf-8").splitlines()
        for line in lines[2:]:
            if m := ARTICLE.match(line):
                chunks.append({"law": lines[0], "article": m.group(1), "text": line})
            elif chunks and line and not HEADING.match(line):
                chunks[-1]["text"] += "\n" + line  # 同一条的后续段落（款、项）
    return chunks
```

逐行读：

- 遇到“第X条”开头的行，就新开一块，并记下法规名和条号，生成回答时要用它们注明出处；
- 遇到章标题，直接跳过；
- 其他行是当前这条的后续段落，接到上一块末尾。

这种“按条切”的做法利用了法规文本自带的结构，每块恰好是一个完整的规定。为什么不按固定字数切、块该多大，第二章第二节再讲。

### 3.2 第 2 步：向量化

```python
def embed(texts: list[str]) -> np.ndarray:
    """第 2 步 向量化：每次最多送 32 段文字，返回形状为（段数，向量维数）的矩阵。"""
    vectors = []
    for i in range(0, len(texts), 32):
        resp = embedder.embeddings.create(model=EMBEDDING_MODEL, input=texts[i : i + 32])
        vectors.extend(item.embedding for item in resp.data)
    return np.array(vectors)
```

- `embeddings.create` 一次可以传入多段文字，返回同样多个向量。分批发送，避免单次请求过大。
- `bge-m3` 把每段文字变成 1024 个数字，这 1024 个数字就是一个**向量**，“1024 维”指的是数字的个数。141 块的向量排在一起，是一张 141 行、1024 列的数字表，数学上叫**矩阵**，形状记作 `(141, 1024)`。
- 建库只在资料变化时做一次；之后每次提问，只需要把问题本身向量化。

### 3.3 第 3 步：检索

嵌入模型在训练时学会了把意思相近的文字放到方向相近的位置上，所以“比较两段文字的意思”就变成了“比较两个向量的方向”。衡量方向有多接近，最常用的是**余弦相似度**（cosine similarity），即两个向量夹角的余弦值：

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}
$$

- $\mathbf{a} \cdot \mathbf{b}$ 是**点积**：对应位置的数相乘再相加。
- $\|\mathbf{a}\|$ 是向量的**长度**（模）：各个数的平方和再开方。
- 结果在 −1 到 1 之间：方向越一致越接近 1，互相垂直为 0，完全相反为 −1。在文本检索中，分数主要用来比较高低：本节输出里出现的分数都在 0.45 到 0.76 之间，判断哪条更相关看排序，而不是看分数是否大于 0。

用两维向量算一遍。设 $\mathbf{a}=(1,2)$，$\mathbf{b}=(2,3)$：

- 点积 $= 1\times2 + 2\times3 = 8$；
- 长度 $\|\mathbf{a}\|=\sqrt{1^2+2^2}=\sqrt5\approx2.236$，$\|\mathbf{b}\|=\sqrt{2^2+3^2}=\sqrt{13}\approx3.606$；
- 余弦相似度 $= 8 \div (2.236\times3.606) \approx 0.992$，两个方向几乎一致。

再换成 $\mathbf{c}=(2,-1)$，点积 $=1\times2+2\times(-1)=0$，余弦相似度为 0，两个方向互相垂直。

嵌入向量有 1024 维，算法完全一样。代码用 numpy 一次算出问题和全部 141 块的相似度：

```python
def retrieve(question: str, chunks: list[dict], vectors: np.ndarray) -> list[tuple[dict, float]]:
    """第 3 步 检索：计算问题向量与每块向量的余弦相似度，取最高的 TOP_K 块。"""
    q = embed([question])[0]
    scores = vectors @ q / (np.linalg.norm(vectors, axis=1) * np.linalg.norm(q))
    top = np.argsort(-scores)[:TOP_K]
    return [(chunks[i], float(scores[i])) for i in top]
```

- `vectors @ q`：矩阵乘以向量。`vectors` 的形状是 `(141, 1024)`，`q` 是 1024 个数，相乘得到 141 个数，即问题与每一块的点积；
- `np.linalg.norm(vectors, axis=1)`：`axis=1` 表示按行计算，每行求一个长度，得到 141 个模；`np.linalg.norm(q)` 是问题向量的模，只有一个数。两者相乘再去除点积，得到 141 个余弦相似度；
- `np.argsort(-scores)[:TOP_K]`：`argsort` 返回“从小到大排序后，各元素原来的下标”，给分数加负号就变成从大到小。比如分数是 `[0.2, 0.9, 0.5]`，`argsort(-scores)` 得到 `[1, 2, 0]`，即下标为 1 的那块（分数 0.9）最相关，下标为 2 的其次。最后取前 `TOP_K`（本节为 3）个下标。

这种做法叫暴力检索：每次都和全部 141 块逐一比较，几百上千块时足够快。数据量越大，逐一比较越慢，多到一定程度就需要专门的近似检索索引，即提前把向量组织好、用一点准确率换取速度的数据结构；具体在什么规模下需要、怎样取舍，第三章第二节再讲。

### 3.4 第 4 步：增强与生成

```python
def generate(question: str, hits: list[tuple[dict, float]]) -> str:
    """第 4 步 增强与生成：把检索到的法条和问题拼成提示词，交给大模型作答。"""
    context = "\n\n".join(chunk["law"] + chunk["text"] for chunk, _ in hits)
    resp = llm.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"<资料>\n{context}\n</资料>\n\n问题：{question}"},
        ],
        temperature=0,
        seed=42,
        **EXTRA,
    )
    return resp.choices[0].message.content
```

提示词的结构与上一节相同：系统提示词规定“只依据资料、注明出处、找不到就直说”，资料用标签包起来，最后是问题。唯一的区别是资料由检索自动选出。每块前面加上法规名，例如“《中华人民共和国劳动法》第四十四条　……”，模型才能写出完整的出处。

### 3.5 完整运行与结果分析

运行 `uv run python code/C1/02_minimal_rag.py`，本机全程约 18 秒，输出如下：

```text
【建库】3 份法规切成 141 块，向量矩阵形状 (141, 1024)

【问题】加班费怎么算？
【检索】0.608  《超龄劳动者基本权益保障暂行规定》第九条
【检索】0.597  《中华人民共和国劳动法》第四十四条
【检索】0.588  《超龄劳动者基本权益保障暂行规定》第十条
【回答】加班费的计算依据《中华人民共和国劳动法》第四十四条的规定，具体如下：

1. 安排劳动者延长工作时间的，支付不低于工资的百分之一百五十的工资报酬【《中华人民共和国劳动法》第44条】；
2. 休息日安排劳动者工作又不能安排补休的，支付不低于工资的百分之二百的工资报酬【《中华人民共和国劳动法》第44条】；
3. 法定休假日安排劳动者工作的，支付不低于工资的百分之三百的工资报酬【《中华人民共和国劳动法》第44条】。

【问题】我退休后被原单位返聘，加班有加班费吗？
【检索】0.598  《超龄劳动者基本权益保障暂行规定》第九条
【检索】0.571  《超龄劳动者基本权益保障暂行规定》第二条
【检索】0.560  《中华人民共和国劳动法》第四十五条
【回答】根据《超龄劳动者基本权益保障暂行规定》第九条，用人单位安排超龄劳动者加班，应当遵守《中华人民共和国劳动法》第四十一条、第四十二条和第四十四条的规定。而《中华人民共和国劳动法》第四十四条明确规定，用人单位安排劳动者延长工作时间的，应当支付不低于工资的百分之一百五十的工资报酬。因此，您退休后被原单位返聘，如果安排加班，应当支付加班费。【《超龄劳动者基本权益保障暂行规定》第九条】【《中华人民共和国劳动法》第四十四条】

【问题】我工作满 5 年了，每年能休几天年假？
【检索】0.754  《职工带薪年休假条例》第三条
【检索】0.715  《职工带薪年休假条例》第五条
【检索】0.707  《中华人民共和国劳动法》第四十五条
【回答】根据《职工带薪年休假条例》第三条，职工累计工作已满1年不满10年的，年休假5天。因此，您工作满5年，每年可以休5天年假。【《职工带薪年休假条例》第3条】
```

逐个看：

- **问题 1**：问题里的“加班费”在法条中一次都没出现，向量检索仍然把《劳动法》第四十四条排进了前 3。回答列全了三档标准，比上一节开卷实验的回答更完整。
- **问题 3**：《职工带薪年休假条例》第三条以 0.754 排第一，回答正确。
- **问题 2 有一个隐患**：检索结果里**没有**《劳动法》第四十四条，但回答引用了它，还说出了“百分之一百五十”的标准。这部分内容不在资料里，来自模型训练时记住的知识，也就是上一节说的“参数化记忆”。
  - **为什么提示词没拦住？** 系统提示词只能“要求”模型只依据资料，不能“强制”。资料里的第九条点名提到了第四十四条，而模型恰好记得这一条，就顺手补上了。
  - **为什么是隐患？** 这次它记对了；如果记错了，用户看到“【《劳动法》第四十四条】”这样的引用，很可能信以为真。
  - **根源在检索。** 第九条明明写了“应当遵守《劳动法》……第四十四条”，检索却没有顺着这个引用把第四十四条取回来。第五章会讲怎样在程序里检查回答引用的条文是否真的出现在资料中，第九章的智能体式 RAG 会让程序沿着引用再检索一次。

再看相似度分数：最相关的几条都在 0.56 到 0.75 之间，彼此差距不大。分数的**相对排序**比绝对数值更有意义。BGE 系列模型的官方说明也提醒，相似度要看相对顺序，如果要按阈值过滤，阈值得根据你自己数据上的分数分布来定[^6]。练习 3 会实际体会这一点。

> 两次运行的结果一样吗？本机重跑一次，检索分数完全相同，问题 2 的回答措辞却略有变化：“而《中华人民共和国劳动法》第四十四条明确规定”变成了“其中，第四十四条明确规定”，结论和引用不变。即使设了 `temperature=0` 和 `seed`，推理服务内部的计算细节也可能让输出出现细小差异[^7]。你看到的措辞和上面不完全一样，是正常现象。

> [本节完整代码：最小 RAG](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/02_minimal_rag.py)

## 四、常见报错与排查

下表前四行的报错原文，都是故意制造错误后实际得到的；后两行的情况没有固定的报错文字：

| 报错原文 | 原因 | 解决办法 |
|---|---|---|
| `openai.APIConnectionError: Connection error.` | Ollama 服务没启动，或 `OPENAI_BASE_URL` 写错 | 打开 Ollama 应用或执行 `ollama serve`；核对 `.env` 中的地址 |
| `openai.NotFoundError: Error code: 404 - model 'qwen3:14b' not found` | `MODEL_NAME` 指定的模型还没下载 | 执行 `ollama pull <模型名>`，或把 `.env` 改成已下载的模型 |
| `openai.NotFoundError: Error code: 404 - model 'bge-large-zh' not found` | `EMBEDDING_MODEL` 指定的嵌入模型还没下载 | 执行 `ollama pull bge-m3`，或改 `.env` |
| `KeyError: 'OPENAI_BASE_URL'` | 没有创建 `.env` | 在项目根目录执行 `cp .env.example .env` |
| 不报错，但回答对不上资料，`prompt_tokens` 远小于预期 | 上下文窗口太小，提示词被截断 | 按 2.4 调大窗口，再用 `02_check_env.py` 检查 |
| 调用时报参数错误，提到 `reasoning_effort` | 所用服务不支持这个参数 | 把 `.env` 中的 `REASONING_EFFORT` 留空 |

## 练习

1. **观察**：把 `02_minimal_rag.py` 中的 `TOP_K` 改成 10 再运行。问题 2 的检索结果里出现《劳动法》第四十四条了吗？排在第几？回答有什么变化？把资料从 3 条加到 10 条，又带来了什么代价？代价可以从两方面看：检索结果里混进了几条与问题无关的条文；用 `time uv run python code/C1/02_minimal_rag.py` 比较前后的运行时间。
2. **解释**：问题 2 的回答引用了《劳动法》第四十四条，说出了 150% 的标准，但 `TOP_K=3` 时的检索结果里并没有这一条。这些内容是从哪来的？结合上一节“参数化记忆”和“非参数化记忆”的区别，说明为什么这是隐患，哪怕这次内容是对的。
3. **修改**：给最小 RAG 加一道“相似度阈值”：检索到的最高分低于阈值时，直接回答“资料中没有找到依据”，不再调用大模型。先打印几个无关问题的最高分，例如“个人所得税专项附加扣除有哪些？”“怎么申请公租房？”，把它们和本节三个问题的最高分放在一起比较，阈值选在两组分数之间。再用“公司裁员，我工作了 3 年 8 个月，能拿多少经济补偿？”试一试。提示：判断加在 `retrieve` 之后、`generate` 之前；`retrieve` 返回的结果已按分数从高到低排好，`hits[0][1]` 就是最高分。参考答案：[code/C1/work_02_threshold.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/work_02_threshold.py)，运行命令 `uv run python code/C1/work_02_threshold.py`。参考答案用 `import_module("02_minimal_rag")` 直接复用本节的函数：运行脚本时，Python 会先在脚本所在的目录里找模块，所以不用写路径。

   <details>
   <summary>参考答案的运行结果与分析（做完再看）</summary>

   ```text
   【问题】我工作满 5 年了，每年能休几天年假？
   【最高分】0.754  《职工带薪年休假条例》第三条
   【回答】根据《职工带薪年休假条例》第三条，职工累计工作已满1年不满10年的，年休假5天。因此，您工作满5年，每年可以休5天年假。【《职工带薪年休假条例》第3条】

   【问题】个人所得税专项附加扣除有哪些？
   【最高分】0.450  《中华人民共和国劳动法》第七十五条
   【回答】资料中没有找到依据（最高分低于阈值，没有调用大模型）

   【问题】怎么申请公租房？
   【最高分】0.519  《中华人民共和国劳动法》第八十四条
   【回答】资料中没有找到依据（最高分低于阈值，没有调用大模型）

   【问题】公司裁员，我工作了 3 年 8 个月，能拿多少经济补偿？
   【最高分】0.583  《职工带薪年休假条例》第三条
   【回答】根据《中华人民共和国劳动法》第二十八条，用人单位依据法律规定解除劳动合同的，应当依照国家有关规定给予经济补偿。但资料中没有找到关于经济补偿具体计算标准的依据。【《中华人民共和国劳动法》第二十八条】
   ```

   参考答案把阈值定为 0.55：本节几个能回答的问题，最高分都在 0.58 以上；明显无关的问题，最高分都不超过 0.52。

   阈值拦住了两个跑题的问题，省下两次模型调用。但它拦不住“裁员”这个问题。这个问题的最高分 0.583 越过了阈值，排第一的却是年休假条例第三条：“累计工作已满 1 年”和“工作了 3 年”字面相近，内容并不相关。真正的计算依据在《劳动合同法》里，而这份法规不在本节的知识库中。好在提示词里的规则起了作用，模型只说了第二十八条能支持的内容，并承认没找到计算标准。

   可见阈值只能过滤明显跑题的问题，查不出“知识库缺资料”。而且阈值和嵌入模型、数据都有关，换了模型或资料就要重新观察分数分布再定。实际应用中，要准备一批“该答”和“不该答”的问题，统计误拦（该答的被拦下）和漏放（不该答的被放过）各有多少，再权衡着定阈值；第六章讲评估时会系统地做这件事。

   </details>

## 小结与下一节

- 本地环境：uv 管理 Python 依赖；Ollama 运行 `qwen3:8b` 和 `bge-m3`；`.env` 决定连到哪个服务。生成和嵌入可以分开配置。
- Ollama 默认的上下文窗口取决于显存，可能只有 4096。超出后提示词会被截到一半左右，而且不报错。用 `ollama ps` 查看窗口大小，用 `02_check_env.py` 检查是否截断，本课建议调到 16384。
- 最小 RAG 就是四步：按条切块 → 向量化 → 余弦相似度检索 → 拼提示词生成。100 行代码就能跑通，口语化的问题也能找到对应的法条。
- 检索没取回的条文，模型可能凭记忆补上，并照样标注出处，这是后面几章要解决的问题。

下一节用 LangChain 重写同一个 RAG，看看框架替我们做了哪些事；还会介绍另一种组织方式：不再“先检索、后生成”，而是让模型自己决定何时检索。

## 参考资料

[^1]: uv 文档：Installing uv. https://docs.astral.sh/uv/getting-started/installation/
[^2]: Ollama 下载页. https://ollama.com/download
[^3]: Ollama 文档：OpenAI compatibility（含 `api_key` “required but ignored” 的示例，以及 Setting the local context size 一节）. https://docs.ollama.com/api/openai-compatibility
[^4]: Ollama 文档：Context length（按显存决定的默认值，以及应用和命令行两种设置方法）. https://docs.ollama.com/context-length
[^5]: Ollama 文档：Troubleshooting（各系统的日志位置）. https://docs.ollama.com/troubleshooting
[^6]: BAAI. bge-large-zh-v1.5 模型卡 FAQ：“what matters is the relative order of the scores, not the absolute value”. https://huggingface.co/BAAI/bge-large-zh-v1.5 （国内可用镜像：https://hf-mirror.com/BAAI/bge-large-zh-v1.5 ）
[^7]: Horace He, Thinking Machines. *Defeating Nondeterminism in LLM Inference*. 2025. https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/
