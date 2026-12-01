# 第三节 用 LangChain 搭建 RAG：两步式与智能体式

上一节用 100 行手写代码跑通了最小 RAG。本节用 LangChain 1.x 重写同一个 RAG，并对比两种组织方式：**两步式**每个问题都固定“先检索、后生成”；**智能体式**由模型自己决定要不要检索、用什么词检索。结论先说在前面：两步式的检索分数和回答与手写版逐字相同，LangChain 省掉的是把各步骤连起来的代码，原理不变；智能体式更灵活，但实测中 8B 小模型不会按要求顺着引用多查一次，可靠性要靠代码兜底。

按步骤操作大约需要 20 分钟。

## 一、LangChain 是什么、适合做什么

**LangChain 是一个 Python 框架，它用统一的接口封装模型、提示词、检索器、工具等组件，让你像搭积木一样把它们组合起来。** 2025 年 10 月发布的 1.0 版本做了大调整：`langchain` 包只保留智能体、消息、工具、模型这些核心构件，旧的链、检索器等搬进了 `langchain-classic`[^1]。这里的“链”指 `RetrievalQA` 这类把检索和问答打包好的旧接口，“检索器”指 `MultiQueryRetriever` 等封装好的检索策略。对新手的直接影响是：网上旧教程里导入这些接口的代码会直接报错，第四部分列出了常见的几种。本节用到的包：

| 包 | 本节用到的内容 | 版本 |
|---|---|---|
| `langchain` | `create_agent`（创建智能体）、`tool`（定义工具） | 1.5.2 |
| `langchain-core` | `Document`、提示词模板、`InMemoryVectorStore`、可组合的 Runnable 接口 | 1.8.5 |
| `langchain-openai` | `ChatOpenAI`、`OpenAIEmbeddings`：通过 OpenAI 兼容接口调用模型 | 1.8.5 |
| `langgraph` | 不直接用；`create_agent` 在它之上运行，作为依赖自动安装 | 1.2.24 |

上一节手写的每一步，在 LangChain 里都有对应的组件：

| 上一节手写 | LangChain 组件 | 作用 |
|---|---|---|
| `{"law": ..., "article": ..., "text": ...}` | `Document(page_content=..., metadata=...)` | 文本块及其元数据 |
| `embed()` | `OpenAIEmbeddings` | 把文字变成向量 |
| `vectors` 矩阵 + `retrieve()` | `InMemoryVectorStore` + `as_retriever()` | 存向量、按相似度检索 |
| `SYSTEM` + f-string | `ChatPromptTemplate` | 提示词模板 |
| `llm.chat.completions.create` | `ChatOpenAI` | 调用生成模型 |
| 把各步串起来的代码 | `\|` 组合（Runnable）或 `create_agent` | 编排流程 |

> 手写 100 行就能跑，为什么还要用框架？

框架的价值在规模变大以后才显现：换一个向量数据库、换一个模型服务，只改一两行；给模型加检索、计算、查数据库等多种工具，不用自己写调用循环；流式输出、调用记录、并发这些工程细节也有现成实现。代价是多了一层封装：出了问题要先弄清框架替你做了什么；而且版本迭代快，1.x 删改了大量旧接口，网上很多教程的代码已经跑不起来（见第四部分）。所以本课先手写看清原理，再用框架落地。

同类框架还有 LlamaIndex、Haystack 等，思路相近；本课只用 LangChain，不展开对比。

## 二、环境准备

本节新增三个依赖，已写进 `pyproject.toml`，在项目根目录执行 `uv sync` 即可安装。确认版本：

```bash
uv pip list | grep -E "^(langchain|langgraph)"
```

```text
langchain            1.5.2
langchain-core       1.8.5
langchain-openai     1.8.5
langchain-protocol   0.0.22
langgraph            1.2.24
langgraph-checkpoint 4.3.2
langgraph-prebuilt   1.1.3
langgraph-sdk        0.4.14
```

`.env` 沿用前两节的配置，不需要改。运行本节代码的前提也和前两节相同：Ollama 已启动，`qwen3:8b` 和 `bge-m3` 已下载，`.env` 已创建。不确定的话，先运行 `uv run python code/C1/02_check_env.py` 检查一遍。Ollama 的上下文窗口建议已按上一节调到 16384；本节的提示词都很短，不调也能运行。

## 三、分步实践

本节有两个示例：[03_langchain_two_step.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/03_langchain_two_step.py)（97 行）实现两步式，[03_langchain_agent.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/03_langchain_agent.py)（51 行）实现智能体式。后者直接复用前者定义的模型和建库函数。

### 3.1 接入模型：`ChatOpenAI` 与 `OpenAIEmbeddings`

```python
llm = ChatOpenAI(
    model=os.environ["MODEL_NAME"],
    base_url=os.environ["OPENAI_BASE_URL"],
    api_key=os.environ["OPENAI_API_KEY"],
    temperature=0,
    seed=42,
    reasoning_effort=os.getenv("REASONING_EFFORT") or None,  # 为空时不传这个参数
)
embeddings = OpenAIEmbeddings(
    model=os.environ["EMBEDDING_MODEL"],
    base_url=os.getenv("EMBEDDING_BASE_URL") or os.environ["OPENAI_BASE_URL"],
    api_key=os.getenv("EMBEDDING_API_KEY") or os.environ["OPENAI_API_KEY"],
    check_embedding_ctx_length=False,  # 直接发送文字；默认会先把文字切成 token 编号再发，Ollama 不接受
)
```

- 两个类读取的仍是 `.env` 里那几个变量，所以换服务的方法和前两节一样。
- `check_embedding_ctx_length=False` 不能省。嵌入模型和大模型一样，处理文字前要先把它切成 token，每个 token 对应词表里的一个整数编号。`OpenAIEmbeddings` 默认会先在本地用 OpenAI 的分词工具 tiktoken 把文字转成编号列表，检查长度（超过 8191 个 token 就拆开），然后发送编号列表。而 Ollama 的嵌入接口只接受字符串或字符串列表，不接受编号[^2]，于是报 `invalid input type`。设为 `False` 后，它跳过这一步，直接发送原文。
- `reasoning_effort` 传 `None` 时，`ChatOpenAI` 不会发送这个参数，等同于上一节“留空”的效果。

### 3.2 把法条装进 `Document`

```python
def load_documents() -> list[Document]:
    """加载与切分：仍按“条”切块，每块包装成 Document，法规名和条号放进 metadata。"""
    docs = []
    for name in LAWS:
        lines = (DATA / name).read_text(encoding="utf-8").splitlines()
        for line in lines[2:]:
            if m := ARTICLE.match(line):
                docs.append(Document(page_content=line, metadata={"law": lines[0], "article": m.group(1)}))
            elif docs and line and not HEADING.match(line):
                docs[-1].page_content += "\n" + line
    return docs
```

切分逻辑和上一节完全相同，只是把字典换成了 `Document`：

- 正文放在 `page_content`，用于向量化和拼进提示词；
- 法规名、条号放在 `metadata`，用于标注出处，也可以用来按条件过滤，第四章第四节会用到。

LangChain 也提供现成的文档加载器和文本切分器，第二章再介绍。

### 3.3 建库与检索：`InMemoryVectorStore`

```python
def build_vector_store() -> InMemoryVectorStore:
    """建库：InMemoryVectorStore 把向量存在内存里，检索时逐一计算余弦相似度。"""
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(load_documents())
    return vector_store
```

`add_documents` 会调用嵌入模型，把每个 `Document` 的 `page_content` 变成向量，连同原文一起存在内存里，相当于上一节的 `embed()` 加上 `vectors` 矩阵。`OpenAIEmbeddings` 每批最多发送 1000 段文字（由 `chunk_size` 参数控制），141 条一批就发完了。建库的时间主要花在这一步；嵌入服务连不上时，报错也出在这里。检索有两种用法：

- `vector_store.similarity_search_with_score(问题, k=3)`：直接返回最相关的 3 个 `Document` 和相似度分数。示例用它打印分数，这个分数就是上一节讲的余弦相似度，越大越相关。
- `vector_store.as_retriever(search_kwargs={"k": 3})`：包装成**检索器**（retriever），输入问题、输出 `Document` 列表，可以接进下面的链里。`search_kwargs` 是转交给底层检索方法的参数，这里只设了返回条数 `k`。`as_retriever` 还支持按分数阈值过滤等其他检索方式[^3]。

### 3.4 两步式：用 `|` 把四步串成一条链

```python
def format_docs(docs: list[Document]) -> str:
    """把检索到的 Document 拼成资料文本，每条前面加上法规名。"""
    return "\n\n".join(doc.metadata["law"] + doc.page_content for doc in docs)


prompt = ChatPromptTemplate.from_messages(
    [("system", SYSTEM), ("human", "<资料>\n{context}\n</资料>\n\n问题：{question}")]
)
# ...
    retriever = vector_store.as_retriever(search_kwargs={"k": TOP_K})
    # 两步式链：问题 → 检索并格式化成资料 → 填进提示词 → 模型生成 → 取出文本
    rag_chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
```

LangChain 的检索器、提示词模板、模型都实现了同一个 **Runnable** 接口：都有 `invoke` 方法，可以用 `|` 首尾相连，前一个的输出作为后一个的输入。这种写法常被称为 LCEL（LangChain Expression Language）。调用 `rag_chain.invoke("加班费怎么算？")` 时，数据这样流动：

```mermaid
flowchart TB
    Q[问题] --> R[retriever<br/>检索 3 条] --> F[format_docs<br/>拼成资料]
    Q --> P0[RunnablePassthrough<br/>原样传递]
    F -- context --> P[prompt<br/>填入模板]
    P0 -- question --> P
    P --> L[llm<br/>生成] --> S[StrOutputParser<br/>取出文本] --> A[回答]
```

- 开头的字典会被自动转换成并行执行的 Runnable：同一个问题被复制成两份，分别送进两路。`context` 一路检索并格式化，`question` 一路原样传递。两路互不依赖，LangChain 会同时执行它们。
- `prompt` 把两路结果填进模板里的 `{context}` 和 `{question}`。
- `StrOutputParser()` 从模型返回的消息对象中取出纯文本。

每一步的输出正好是下一步需要的输入：

| 步骤 | 输入 | 输出 |
|---|---|---|
| `retriever` | 问题（字符串） | `Document` 列表 |
| `format_docs` | `Document` 列表 | 资料文本（字符串） |
| `RunnablePassthrough()` | 问题（字符串） | 原样的问题 |
| `prompt` | `{"context": 资料文本, "question": 问题}` | 填好的提示（系统消息加用户消息） |
| `llm` | 填好的提示 | 模型回复的消息对象 |
| `StrOutputParser()` | 消息对象 | 回答文本 |

`format_docs` 只是一个普通函数，`retriever | format_docs` 照样成立：`|` 两边只要有一边是 Runnable，另一边的普通函数就会被自动包装成 Runnable，它的参数就是上一步的输出，它的返回值就是这一步的输出。整条链本身也是一个 Runnable，`invoke` 就是“执行”：给一个输入，按顺序跑完每一步，返回最后的输出。

想看每一步实际收到、产出了什么，可以把链拆开单独调用。例如在 `rag_chain` 定义之后加两行：

```python
print(retriever.invoke("加班费怎么算？"))                  # Document 列表
print((retriever | format_docs).invoke("加班费怎么算？"))  # 拼好的资料文本
```

运行 `uv run python code/C1/03_langchain_two_step.py`，本机全程约 12 秒，输出节选如下：

```text
【问题】加班费怎么算？
【检索】0.608  《超龄劳动者基本权益保障暂行规定》第九条
【检索】0.597  《中华人民共和国劳动法》第四十四条
【检索】0.588  《超龄劳动者基本权益保障暂行规定》第十条
【回答】加班费的计算依据《中华人民共和国劳动法》第四十四条的规定，具体如下：
...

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

和上一节手写版对照：9 个检索分数一个不差，三个回答也逐字相同，连问题 2 凭记忆补出第四十四条的毛病都一样。这说明 LangChain 没有改变任何原理：嵌入模型相同、余弦相似度相同、提示词相同，结果自然相同。它省掉的只是把各步骤连起来的代码。

> [本节完整代码：两步式](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/03_langchain_two_step.py)

### 3.5 智能体式：用 `create_agent` 让模型自己决定检索

两步式不管问什么都先检索一次，用的检索词就是用户原话。**智能体**（agent）换了一种思路：把检索做成一个**工具**（tool），交给模型；模型读完问题后自己决定调不调用、用什么词调用、调用几次。工具的执行结果会作为新消息交还给模型，直到模型给出最终回答：

```mermaid
flowchart LR
    U[用户问题] --> M[模型]
    M -- 需要资料 --> T[调用工具<br/>search_laws]
    T -- 法条原文 --> M
    M -- 不需要或已足够 --> A[最终回答]
```

定义工具只需要一个带文档字符串的函数，加上 `@tool` 装饰器：

```python
@tool
def search_laws(query: str) -> str:
    """在劳动法规知识库中检索与 query 最相关的 3 条法条，返回法条原文。
    query 可以是问题，也可以是“《中华人民共和国劳动法》第四十四条”这样的法规名加条号。"""
    return base.format_docs(vector_store.similarity_search(query, k=base.TOP_K))
```

函数名、参数和文档字符串会被转换成工具说明，随请求一起发给模型。模型能看到：有一个叫 `search_laws` 的工具，它接收一个字符串参数 `query`，用途是文档字符串里写的那段话。模型决定使用工具时，回复里不写答案，而是返回一个结构化的工具调用，内容是工具名加参数，比如下面输出中“【调用工具】”那一行对应的 `{"name": "search_laws", "args": {"query": "退休后被原单位返聘，加班有加班费吗"}}`。所以文档字符串要写清楚用途和参数的写法。然后创建智能体：

```python
SYSTEM = (
    "你是劳动法问答助手，可以用 search_laws 工具检索劳动法规原文。回答劳动法问题前先检索；"
    "如果检索到的法条写明要依照或遵守另一条法条，而那一条还没有检索到，就用“法规名+条号”再检索一次。"
    "只依据检索到的法条回答，每个结论后用【《法规名》第X条】注明依据；检索不到依据时，回答“资料中没有找到依据”。"
)
# ...
agent = create_agent(model=base.llm, tools=[search_laws], system_prompt=SYSTEM)
# ...
        result = agent.invoke({"messages": [{"role": "user", "content": question}]})
```

- `create_agent` 是 LangChain 1.x 创建智能体的标准入口，它替代了旧版的 `create_react_agent`[^1]。
- 智能体内部是一个循环：先调用模型；如果模型的回复里带有**工具调用**（工具名加上 JSON 格式的参数），就执行对应的 Python 函数，把返回值包装成一条“工具消息”追加到对话里，再调用一次模型；直到模型的回复里不再有工具调用，这条回复就是最终回答。
- 调用时传入消息列表，返回值里的 `result["messages"]` 按顺序记录了全过程。示例中的 `print_trace` 按消息类型把它们逐条打印出来：

  | `msg.type` | 含义 | 示例用到的字段 |
  |---|---|---|
  | `human` | 用户消息 | `content`：问题 |
  | `ai` | 模型回复 | `tool_calls`：工具调用列表，每项有 `name`（工具名）和 `args`（参数）；列表为空时，`content` 就是回答 |
  | `tool` | 工具结果 | `content`：工具函数的返回值 |

- 系统提示词特意加了一条：法条引用了别的条文、而那条还没检索到时，要再检索一次。这是针对上一节问题 2 的毛病。
- 示例开头用 `import_module("03_langchain_two_step")` 复用两步式脚本里的模型和函数。文件名以数字开头，不能写成 `import` 语句；运行脚本时，Python 会在脚本所在的目录 `code/C1/` 里找到这个文件。导入时会执行那个文件的顶层代码，即定义模型和函数；`if __name__ == "__main__":` 下面的部分不会执行。

运行 `uv run python code/C1/03_langchain_agent.py`，本机全程约 10 秒，输出如下：

```text
【问题】你好，你是谁？（2 条消息，1.4 秒）
【回答】我是劳动法问答助手，专门帮助解答与劳动法相关的问题。如果您有任何关于劳动法的疑问，欢迎随时向我提问！

【问题】我退休后被原单位返聘，加班有加班费吗？（4 条消息，5.4 秒）
【调用工具】search_laws({'query': '退休后被原单位返聘，加班有加班费吗'})
【工具返回】《超龄劳动者基本权益保障暂行规定》第九条、《超龄劳动者基本权益保障暂行规定》第二条、《中华人民共和国劳动法》第四十五条
【回答】根据《超龄劳动者基本权益保障暂行规定》第九条，用人单位安排超龄劳动者加班的，应当遵守《中华人民共和国劳动法》第四十一条、第四十二条和第四十四条的规定。因此，如果返聘后加班，用人单位应当依法支付加班费。【《超龄劳动者基本权益保障暂行规定》第九条】

同时，根据《中华人民共和国劳动法》第四十四条，用人单位应当按照下列标准支付加班费：工作日延长工作时间的，支付不低于工资的百分之一百五十的工资报酬；休息日安排工作又不能安排补休的，支付不低于工资的百分之二百的工资报酬；法定休假日安排工作的，支付不低于工资的百分之三百的工资报酬。【《中华人民共和国劳动法》第四十四条】
```

两个问题展示了智能体的两面：

- **灵活**：问候语不需要资料，模型没有调用工具，直接回答，只有 2 条消息（用户问题和回答）。换成两步式，这句问候也会被拿去检索一遍。
- **不可控**：问题 2 检索到的第九条写明“应当遵守《劳动法》……第四十四条”，系统提示词也要求这种情况再检索一次，模型却没有照做，直接凭记忆写出了第四十四条的三档标准，还标了出处。工具一共只调用了一次，4 条消息依次是：用户问题、工具调用、工具结果、回答。提示词只能“要求”，模型能不能做到，取决于它的能力。在这一点上，8B 模型并不可靠。

### 3.6 两种方式怎么选

| | 两步式 | 智能体式 |
|---|---|---|
| 要不要检索 | 每个问题都检索 | 模型决定，问候语不检索 |
| 检索词 | 用户原话 | 模型自己写，可能改写得更好，也可能更差（练习 1） |
| 调用模型的次数 | 固定 1 次 | 不固定；本节问题 2 调用了 2 次：先决定调用工具，再生成回答 |
| 可控性 | 高：流程写死在代码里 | 低：取决于模型能力 |
| 适合 | FAQ、文档问答等流程固定的场景 | 需要多种工具、多步查询的场景 |

这与 LangChain 文档的总结一致：两步式可控、延迟可预期，智能体式灵活但延迟不固定[^4]。

本课的综合项目以两步式为主干。第七章和第九章会用 LangGraph 把智能体的关键步骤写进代码，比如“检索 → 判断资料够不够 → 不够就换个说法再查”，在灵活和可控之间找平衡。

> [本节完整代码：智能体式](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/03_langchain_agent.py)

## 四、常见报错与排查

LangChain 1.x 删改了大量旧接口，网上的旧教程是最大的“坑”。下表的报错原文都是实际运行得到的：

| 报错原文 | 原因 | 解决办法 |
|---|---|---|
| `ModuleNotFoundError: No module named 'langchain.text_splitter'` | 文本切分器已经拆到单独的 `langchain-text-splitters` 包 | `uv add langchain-text-splitters`，改为 `from langchain_text_splitters import ...`；第二章第二节会用到 |
| `ModuleNotFoundError: No module named 'langchain.chains'` | `RetrievalQA` 等旧链已经移到 `langchain-classic`[^1] | 新代码用 `\|` 组合或 `create_agent`；维护旧代码时 `uv add langchain-classic`，并把导入改成 `langchain_classic.chains` |
| `ModuleNotFoundError: No module named 'langchain_community'` | 第一章到第五章没有安装这个包（第六章第二节安装 RAGAS 时，它作为依赖被装上，之后不再报这个错）；它已于 2026 年 5 月宣布停止维护，仓库在 6 月归档[^5] | 新代码改用对应的独立集成包，例如 `langchain-openai` |
| `openai.BadRequestError: Error code: 400 - invalid input type` | `OpenAIEmbeddings` 默认发送 token 编号，Ollama 的嵌入接口不接受 | 加上 `check_embedding_ctx_length=False`，见 3.1 |

模型和服务相关的报错，比如连接不上、模型没下载、上下文被截断，和上一节相同，见[上一节](../chapter1/02_minimal_rag.md)第四部分“常见报错与排查”。

## 练习

1. **观察**：打开 qwen3 的思考模式：在 `.env` 中把 `REASONING_EFFORT` 留空，即改成 `REASONING_EFFORT=`。这一行会被读成空字符串，代码里的 `or None` 把它变成 `None`，`ChatOpenAI` 就不再发送这个参数，`qwen3:8b` 会按默认设置开启思考（`ollama show qwen3:8b` 显示它的 thinking 默认为 `true`）。再运行 `uv run python code/C1/03_langchain_agent.py`，对比关闭思考时的输出：检索词变了吗？两个问题各用了多少秒？回答里有没有资料之外的内容？

   - 思考打开后，连“你好”这样的问题也会明显变慢，可以据此确认设置已经生效。
   - 判断回答是否超出资料：把回答里的每个说法，和“【工具返回】”列出的那几条法条逐一对照。
   - 做完记得把 `REASONING_EFFORT` 改回 `none`。

   <details>
   <summary>作者运行的结果（输出节选，做完再看）</summary>

   ```text
   【问题】你好，你是谁？（2 条消息，4.7 秒）
   ...
   【问题】我退休后被原单位返聘，加班有加班费吗？（4 条消息，23.6 秒）
   【调用工具】search_laws({'query': '退休人员加班费'})
   【工具返回】《超龄劳动者基本权益保障暂行规定》第九条、《超龄劳动者基本权益保障暂行规定》第一条、《超龄劳动者基本权益保障暂行规定》第二条
   【回答】根据相关规定，退休人员被返聘后加班是否支付加班费需分情况分析：
   ...
   2. **特殊情形**：若用人单位与您约定实行综合计算工时制或不定时工作制（如高管、司机等特殊岗位），可能不适用标准工时制下的加班费规定，但需以双方书面约定及当地人社部门审批为准。
   ...
   ```

   这次运行里，模型把检索词改写成了“退休人员加班费”，第二个问题从 5.4 秒变成 23.6 秒。它仍然没有去查第四十四条，回答里还出现了综合计算工时、不定时工作制等资料中根本没有的内容。思考模式不等于更守规矩。每次运行的结果可能不同，作者另一次试验时，模型把检索词改成了“退休人员返聘 劳动关系”，连第九条都没检索到。

   </details>

2. **解释**：3.4 中 LangChain 两步式的 9 个检索分数、3 个回答，与上一节的手写版逐字相同。结合 3.1 到 3.4 的代码，分两部分说明原因：哪些事情改由 LangChain 的组件完成了（列出组件名）？哪些计算本质上没有变化？

3. **修改**：既然不能指望模型自己顺着引用去查，就在代码里做：修改 `search_laws`，如果检索到的法条里写着“《某法》第X条”或“本法第X条”，就把被引用的条文也一并返回。可以分三步做，每一步都能单独验证：

   1. **建索引**：用 `base.load_documents()` 建一个字典 `INDEX = {(法规名, 条号): Document}`。验证：`INDEX[("《中华人民共和国劳动法》", "第四十四条")].page_content` 应该以“第四十四条　有下列情形之一的”开头。
   2. **找引用**：写一个函数 `referenced_docs(doc)`，用下面的正则表达式找出 `doc` 引用的条文：

      ```python
      NUMS = r"(?:第[一二三四五六七八九十百零]+条[、和及]?)+"
      CITED = re.compile(rf"(《[^》]+》|本法)({NUMS})")
      ```

      `CITED.findall(文本)` 返回若干个二元组。第一个元素是法规名（如“《中华人民共和国劳动法》”）或“本法”；第二个元素是一串条号，如“第四十一条、第四十二条和第四十四条”。三个例子：

      | 文本片段 | `CITED.findall` 的结果 |
      |---|---|
      | 应当遵守《中华人民共和国劳动法》第四十一条、第四十二条和第四十四条的规定 | `[('《中华人民共和国劳动法》', '第四十一条、第四十二条和第四十四条')]` |
      | 延长工作时间不受本法第四十一条规定的限制 | `[('本法', '第四十一条')]` |
      | 应当依照《国务院关于职工工作时间的规定》、《全国年节及纪念日放假办法》的规定 | `[]`：书名号后面没有紧跟条号，不算引用具体条文 |

      对第二个元素再用 `re.findall(r"第[一二三四五六七八九十百零]+条", ...)` 拆出每个条号；遇到“本法”就换成 `doc` 自己的法规名；最后到 `INDEX` 里查出对应的 `Document`。验证：对《超龄劳动者基本权益保障暂行规定》第九条调用，应返回《劳动法》第四十一、四十二、四十四条；对《劳动法》第四十二条调用，应返回“本法第四十一条”，即《劳动法》第四十一条。
   3. **改工具**：在 `search_laws` 里，对检索到的每一条调用 `referenced_docs`，把还不在列表里的条文追加到末尾，再格式化返回。

   参考答案：[code/C1/work_03_expand_refs.py](https://github.com/hiyishui/rag-tutorial/blob/main/code/C1/work_03_expand_refs.py)，运行命令 `uv run python code/C1/work_03_expand_refs.py`。

   <details>
   <summary>参考答案的运行结果与分析（做完再看）</summary>

   ```text
   【问题】我退休后被原单位返聘，加班有加班费吗？
   【调用工具】search_laws({'query': '退休后被原单位返聘，加班有加班费吗'})
   【工具返回】《超龄劳动者基本权益保障暂行规定》第九条、《超龄劳动者基本权益保障暂行规定》第二条、《中华人民共和国劳动法》第四十五条、《中华人民共和国劳动法》第四十一条、《中华人民共和国劳动法》第四十二条、《中华人民共和国劳动法》第四十四条
   【回答】根据《超龄劳动者基本权益保障暂行规定》第九条，用人单位安排超龄劳动者加班，应当遵守《中华人民共和国劳动法》第四十一条、第四十二条和第四十四条的规定。这意味着，如果返聘的退休人员加班，用人单位应当按照劳动法的相关规定支付加班费。

   具体来说：

   1. 如果安排超龄劳动者延长工作时间，应当支付不低于工资的百分之一百五十的工资报酬【《中华人民共和国劳动法》第44条】；
   2. 如果在休息日安排工作且不能安排补休，应当支付不低于工资的百分之二百的工资报酬【《中华人民共和国劳动法》第44条】；
   3. 如果在法定休假日安排工作，应当支付不低于工资的百分之三百的工资报酬【《中华人民共和国劳动法》第44条】。

   因此，退休后被返聘的人员，如果加班，用人单位应当依法支付加班费。
   ```

   工具在返回第九条时，自动带上了它引用的第四十一、四十二、四十四条。这一次，回答里的三档加班费标准都能在资料中找到原文，出处终于名副其实。

   这种做法把“顺着引用查”的逻辑从提示词搬进了代码：不依赖模型能力，每次都会执行，结果可预期。代价是只能处理写成“《某法》第X条”“本法第X条”这种格式的引用，而且资料会变多。第九章的 GraphRAG 会把条文之间的引用关系建成一张图，系统地做这件事。

   </details>

## 小结与下一节

- LangChain 1.x 用统一接口封装了 RAG 的各个组件：`Document`、`OpenAIEmbeddings`、`InMemoryVectorStore`、`ChatPromptTemplate`、`ChatOpenAI`。原理与手写版相同，结果也相同。
- 两步式用 `|` 把“检索 → 格式化 → 提示词 → 模型”串成一条链，流程固定、可控。
- 智能体式用 `create_agent` 把检索交给模型调度，灵活但不可控：小模型未必按要求多查一次，关键的步骤最好写进代码。
- 网上的旧教程大量使用 1.x 已经删除或搬家的接口。遇到 `ModuleNotFoundError`，先查迁移指南。

第一章到此结束：你已经知道 RAG 是什么，并用手写和框架两种方式跑通了它。前三节的法规都是事先整理好的纯文本，而真实资料往往是网页、Word、PDF，还夹着页眉页脚和表格。下一章从第一步开始补课：怎样把各种格式的文档可靠地读进来，再切成合适的块。

## 参考资料

[^1]: LangChain 文档：LangChain v1 migration guide（包结构精简、`langchain-classic`、`create_react_agent` → `create_agent`）. https://docs.langchain.com/oss/python/migrate/langchain-v1
[^2]: Ollama 文档：OpenAI compatibility，`/v1/embeddings` 支持的 `input` 类型. https://docs.ollama.com/api/openai-compatibility
[^3]: LangChain 文档：Build a semantic search engine（`InMemoryVectorStore`、检索器与检索方式）. https://docs.langchain.com/oss/python/langchain/knowledge-base
[^4]: LangChain 文档：Retrieval（RAG architectures：2-Step RAG、Agentic RAG、Hybrid）. https://docs.langchain.com/oss/python/deepagents/retrieval
[^5]: LangChain. *Sunsetting `langchain-community`*（GitHub issue #674，2026-05-22）. https://github.com/langchain-ai/langchain-community/issues/674
