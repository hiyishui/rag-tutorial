# 劳动法问答助手

《RAG 从入门到进阶》第三、四部分的综合项目：只依据官方发布的法规原文回答劳动问题，每个结论标出具体法条，查不到依据时明确说不知道，并能识别已经废止或被新规替代的条款。设计和讲解见[第八章第一节 项目背景与架构](../../docs/chapter8/20_project_architecture.md)和之后各节。

## 环境

项目有自己独立的依赖（用 `uv init --no-workspace` 创建，和教程根目录的环境互不影响），所有命令都在本目录下运行：

```bash
cd code/project
uv sync                      # 安装依赖
cp .env.example .env         # 只有调用模型的命令需要；改用云端服务时修改其中的地址、密钥和模型名
```

调用模型的命令需要本机 Ollama 已拉取 `qwen3:8b`，和教程前面各章相同。

电脑开着系统代理（比如 Clash 一类的代理软件设置了系统 HTTP 代理）时，Python 会读到它，连访问本机 Ollama 的请求也绕道代理。代理断开连接时，请求会一直等到超时（OpenAI 客户端默认 600 秒），像是程序卡住了。运行前设置一下，让本机地址不走代理：

```bash
export NO_PROXY=localhost,127.0.0.1
```

## 命令

```bash
uv run python main.py fetch        # 下载 19 份文件的 20 个官方页面，缓存到 data/project/raw/（约 25 秒）
uv run python main.py survey       # 概览语料：每份文件的正文容器、条数、条号写法、章节层级和字数
uv run python main.py closed-book  # 不检索，直接把 5 个典型请求交给模型（约 1.5 分钟）
uv run python main.py build-data   # 按条解析全部页面，检查通过后写入 data/project/laws.jsonl（不到 1 秒）
uv run python main.py build-index  # 把 laws.jsonl 写进 Milvus Lite，建向量和 BM25 两路索引（第一次约 25 秒）
uv run python main.py search "劳动合同法第三十九条是怎么规定的？"  # 检索一个问题，列出前 5 条
uv run python main.py search       # 不给问题时，检索 5 个典型请求，标出依据
uv run python main.py ask "试用期公司可以随便辞退我吗？"  # 回答一个问题，边生成边输出，最后列出引用的法条
uv run python main.py evaluate     # 在评测集的 50 题上跑一遍完整流程，按题型打印检索和生成的成绩（约 3 分钟）
uv run python main.py chat         # 命令行多轮对话：追问会结合前文改写，/new 开始新对话，/exit 退出
uv run python main.py web          # 网页界面：浏览器打开 http://127.0.0.1:7860 ，按 Ctrl+C 停止
uv run python main.py agent "我是男职工，1970 年 5 月出生，哪年哪月退休？"  # 用 Agentic RAG 工作流回答，列出每一步
uv run python main.py graph 劳动合同法第四十一条  # 查引用与废止关系：它引用了谁、被谁引用；不给条文时打印图的概况
uv run python main.py service "试用期最长能约定多久？"  # 以服务的方式回答：输入检查、答案缓存、输出检查，记下每一步的用时
```

`build-data` 读的是 `raw/` 里缓存的页面，要先运行 `fetch`。解析好的 `laws.jsonl` 已随仓库提交，后面各节直接读它，不下载也能运行。

`build-index` 需要本机 Ollama 已拉取 `bge-m3`（嵌入模型的地址、密钥和模型名见 `.env.example`）。它只给新增和变了的记录算向量；`laws.jsonl` 没变时什么都不做。加 `--rebuild` 会删掉旧索引、全部重算。

`search` 要先建好索引；第一次重排时从 ModelScope 下载重排模型 `BAAI/bge-reranker-v2-m3`（约 2.3 GB），之后每启动一次命令都要加载它，要几秒到半分钟。

`ask` 在 `search` 的基础上再调用生成模型（`.env` 里的 `MODEL_NAME`，默认 `qwen3:8b`）。写错条号、只写条号不写法规名这几种情况由程序直接回答，不调用模型。

`evaluate` 读 `data/project/eval_set.json`，回答存在 `data/project/cache/evaluate.json`（不提交）。改动检索或生成以后运行一遍，和改动前的成绩对比。

`search`、`ask`、`evaluate`、`chat`、`web`、`agent` 检索之前要不要变换问题，由 `config.py` 的 `QUERY_MODE` 决定。默认 `"none"`，和第八章一样；改成 `"glossary"`，会先查 `data/project/glossary.json` 这张对照表，在问题后面补上口语说法对应的法律用语，再检索（第九章第一节，推荐打开）。

`chat` 和 `web` 在 `ask` 的基础上支持多轮对话：追问先结合上一轮改写成完整的问题再检索，改写过的会先说明按什么问题检索。`chat` 也能用管道输入，一行一个问题，比如 `printf '试用期最长能约定多久？\n这期间工资最低多少？\n' | uv run python main.py chat`。`web` 用 Gradio 做界面，每个打开页面的人各有一段对话，刷新页面就重新开始；地址和端口在 `config.py` 的 `WEB_HOST`、`WEB_PORT` 里改。界面没有登录，只适合在本机使用。

`agent` 用第九章第三节的工作流回答一个问题：模型先判断要不要计算、从问题里读出参数，经济补偿、年休假工资、延迟以后的退休时间由程序按法条规则计算；检索后顺着引用补上被引用的条文，有款被废止的补上废止它的那一条；模型再判断资料够不够，不够就补查一次，然后生成。每题调用 3 次模型，用时约是 `ask` 的两倍；`ask`、`chat`、`web` 不受影响。

`graph` 从 `laws.jsonl` 建一张引用与废止关系图（第九章第四节）：条文是节点，条文里写明的引用、`repealed` 字段记的废止、`note` 字段记的修改是边。给一条条文，列出它引用了哪些、被哪些引用、废止和修改关系，比如“第四十一条被哪些条文引用”，检索答不了，查图就有。只读 `laws.jsonl`，不用模型和索引。

`service` 以服务的方式回答一个问题（第九章第五节）：先做输入检查，拦下要求忽略规则、套取提示词的问题；再查答案缓存 `data/project/cache/answers.sqlite`，同一个问题（去掉空白和句末标点后一字不差）直接返回；没命中才检索、生成，生成用加了一条防注入要求的提示词；最后做输出检查，回答里有提示词原文、没标依据时拦下。每次回答的每一步用时追加到 `data/project/cache/traces.jsonl`。缓存的键里带版本号，`laws.jsonl`、模型、提示词、查询理解的模式任何一样变了，旧答案自动作废。

## 目录

```text
code/project/
├── main.py                      # 命令行入口
├── config.py                    # 集中配置：路径、模型服务、下载参数、查询理解的开关、网页界面
├── modules/
│   ├── data_preparation.py      # 数据准备：获取页面、定位正文、概览（第八章第一节）
│   ├── law_parser.py            # 数据准备（续）：按条解析、合并修正、标注废止、检查（第八章第二节）
│   ├── index_construction.py    # 索引构建：检索文字、向量、BM25、增量更新、自查（第八章第三节）
│   ├── retrieval.py             # 检索：条号直达、混合检索、重排（第八章第四节）
│   ├── generation.py            # 生成：组织资料、带法条引用的回答、核对引用、拒答（第八章第五节）
│   ├── evaluation.py            # 评估：评测集、检索和生成的指标、忠实度评判、配对 bootstrap（第八章第六节）
│   ├── conversation.py          # 应用：多轮对话，改写追问、沿用上一轮引用的条文（第八章第七节）
│   ├── query.py                 # 查询理解：对照表补法律用语，以及模型改写、HyDE、分解（第九章第一节）
│   ├── index_enhancement.py     # 索引增强：模型为每条写说明、子块、父块（第九章第二节）
│   ├── tools.py                 # 计算工具：经济补偿、年休假工资、延迟以后的退休时间（第九章第三节）
│   ├── agent.py                 # Agentic RAG 工作流：规划、计算、顺着引用和废止补全、判断资料够不够（第九章第三节）
│   ├── graph.py                 # 引用与废止关系图：建图、走一步的邻居、查关系（第九章第四节）
│   ├── production.py            # 工程化：答案缓存、链路追踪、输入和输出检查（第九章第五节）
│   └── llm.py                   # 调用生成模型
├── experiments/                 # 支撑设计决定的对照实验，不属于助手本身
├── exercises/                   # 各节练习的参考答案
├── .env.example
├── pyproject.toml
└── uv.lock
```

数据在仓库根目录的 `data/project/`：`sources.json` 是 19 份文件的名称、效力级别、日期和来源页面，`typical_requests.json` 是项目各节用来展示效果的 5 个典型请求，`eval_set.json` 是 50 题的评测集，`faithfulness_labels.json` 是作者对主方案回答的忠实度标注，`dialogues.json` 是 6 段对话的多轮评测，`glossary.json` 是口语说法和法律用语的对照表，`contexts.jsonl` 是模型读整部法规后为每条写的说明，`retirement_table.json` 是从延迟退休对照表里抄录的 24 行，`attacks.json` 是提示注入的 10 道攻击题，`laws.jsonl` 是解析出的 807 条记录（一行一条），`raw/` 是下载的原始页面，`laws.db/` 是 Milvus Lite 数据库，`cache/` 是评估时生成的回答和评判结果（后三个都不提交）。来源与许可见 [data/README.md](../../data/README.md)。
