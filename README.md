<!-- explain-and-build: status=confirmed -->
# RAG 从入门到进阶

> 从手写一个最小 RAG 起步，到亲手做出能引用法条、可评估、可持续优化的劳动法问答助手。

**[在线阅读完整教程](https://hiyishui.github.io/rag-tutorial/)**

## 项目简介

大模型不知道训练截止之后发布的新规，还会编造看起来很像样的法条编号。检索增强生成（RAG）让模型先从可信资料里查到依据，再根据依据回答，并给出出处。

这门教程把 RAG 拆成数据准备、索引、检索、生成、评估五个环节，逐个讲清原理和取舍。每个知识点先用几十行代码手写一遍，看清它到底做了什么；再用 LangChain / LangGraph 落地。最后用一个综合项目——基于官方法规原文的“劳动法问答助手”——把前面的知识串起来，并在优化篇里用同一套评测集逐项验证查询改写、上下文增强、Agentic RAG、GraphRAG 的实际效果。

学习方式是“原理讲解 + 代码实践 + 综合项目”。全部代码默认在本机运行：Ollama 提供 `qwen3:8b` 和 `bge-m3`，向量库用不需要 Docker 的 Milvus Lite，不需要任何云端密钥；也可以通过环境变量切换到任何 OpenAI 兼容的云端服务。

想在浏览器里按目录阅读全部章节，按下文“[本地阅读](#本地阅读)”启动文档站点即可：只需一条命令，不用安装依赖。

## 学完你能做什么

- 说清 RAG 的工作原理，以及它和微调、长上下文各自适合什么场景
- 为中文文档选择合适的解析、分块、嵌入和索引方案，并说得出理由
- 用混合检索、重排、查询改写、元数据过滤提升检索质量，并用指标证明确实提升了
- 让模型给出带出处的回答，在证据不足时拒答，正确处理多轮对话
- 用评测集和自动化指标衡量 RAG 系统，判断问题出在检索还是生成
- 用 LangGraph 实现 Agentic RAG，知道 GraphRAG 适合解决什么问题、代价是什么
- 独立完成综合项目：一个在本机运行、回答带法条引用、有评测基线、可以逐步优化的劳动法问答助手

## 适合谁

会写 Python、调用过大模型 API，想系统掌握 RAG，并把它做到“能用、可信、可评估”的开发者。

**前置要求**

- Python 基础：函数、类、包管理、命令行
- 调用过大模型 API，知道 messages、temperature、token 是什么
- 不需要机器学习背景；用到的数学（向量、余弦相似度、简单的概率）会在文中讲清
- 一台 16 GB 以上内存的电脑（Apple Silicon、NVIDIA 显卡或纯 CPU 都可以，纯 CPU 会慢一些）

## 课程大纲

> 图例：`[x]` 已完成并验证 · `[ ]` 未开始 · `⚠️ 未验证：原因` 已写完，但代码没能运行验证
>
> 每节后的括号：小节类型 · 对应的综合项目模块。节号（文件名前缀）在全书连续编号，下文“模块 × 知识点映射表”用它指代小节。
>
> 未完成的小节只写标题和计划路径，不加链接；写完后改成链接，例如 `- [x] [第一节 RAG 是什么](./docs/chapter1/01_what_is_rag.md)（概念型 · —）`

### 第一部分 基础：从零跑通 RAG

**第一章 初识 RAG**

- [x] [第一节 RAG 是什么：让模型先查资料再回答](./docs/chapter1/01_what_is_rag.md)（概念型 · —）
- [x] [第二节 环境准备与手写最小 RAG](./docs/chapter1/02_minimal_rag.md)（上手型 · 全部模块的雏形）
- [x] [第三节 用 LangChain 搭建 RAG：两步式与智能体式](./docs/chapter1/03_langchain_rag.md)（上手型 · 应用）

**第二章 数据准备**

- [x] [第一节 文档加载与解析](./docs/chapter2/04_document_parsing.md)（方法型 · 数据准备）
- [x] [第二节 文本分块](./docs/chapter2/05_text_chunking.md)（方法型 · 数据准备）

**第三章 向量化与索引**

- [x] [第一节 向量嵌入](./docs/chapter3/06_embeddings.md)（概念型 · 索引构建）
- [x] [第二节 向量检索与 ANN 索引](./docs/chapter3/07_ann_index.md)（概念型 · 索引构建）
- [x] [第三节 Milvus 向量数据库上手](./docs/chapter3/08_milvus.md)（上手型 · 索引构建）

### 第二部分 进阶：把 RAG 做准、做可信

**第四章 检索优化**

- [x] [第一节 混合检索：BM25 与向量检索互补](./docs/chapter4/09_hybrid_search.md)（方法型 · 检索）
- [x] [第二节 重排序：两阶段检索](./docs/chapter4/10_reranking.md)（方法型 · 检索）
- [x] [第三节 查询改写与扩展](./docs/chapter4/11_query_rewriting.md)（方法型 · 查询理解）
- [x] [第四节 查询构建与路由：元数据过滤、条号直达与 Text2SQL](./docs/chapter4/12_query_construction.md)（方法型 · 检索）
- [x] [第五节 高级索引：父子块、上下文增强与多表示索引](./docs/chapter4/13_advanced_indexing.md)（方法型 · 索引增强）

**第五章 生成与对话**

- [x] [第一节 生成：上下文组织、引用溯源与拒答](./docs/chapter5/14_generation.md)（方法型 · 生成）
- [x] [第二节 多轮对话 RAG](./docs/chapter5/15_conversational_rag.md)（方法型 · 应用）

**第六章 评估**

- [x] [第一节 RAG 评估：评测集与指标](./docs/chapter6/16_evaluation.md)（方法型 · 评估）
- [x] [第二节 RAGAS 自动化评估上手](./docs/chapter6/17_ragas.md)（上手型 · 评估）

**第七章 进阶范式**

- [x] [第一节 Agentic RAG：让模型自己决定怎么检索](./docs/chapter7/18_agentic_rag.md)（概念型 · 智能体）
- [x] [第二节 GraphRAG：用图结构增强检索](./docs/chapter7/19_graph_rag.md)（概念型 · 图谱）

### 第三部分 项目实战

**第八章 劳动法问答助手**

- [x] [第一节 项目背景与架构](./docs/chapter8/20_project_architecture.md)（项目型 · 全部模块）
- [x] [第二节 数据准备：法规获取、按条解析与时效标注](./docs/chapter8/21_project_data.md)（项目型 · 数据准备）
- [x] [第三节 索引构建：向量与 BM25 双路索引](./docs/chapter8/22_project_index.md)（项目型 · 索引构建）
- [x] [第四节 检索：条号直达、混合检索与重排](./docs/chapter8/23_project_retrieval.md)（项目型 · 检索）
- [x] [第五节 生成：带法条引用的回答与拒答](./docs/chapter8/24_project_generation.md)（项目型 · 生成）
- [x] [第六节 评估：评测集、指标与基线对比](./docs/chapter8/25_project_evaluation.md)（项目型 · 评估）
- [x] [第七节 系统整合：命令行、Web 界面与多轮对话](./docs/chapter8/26_project_app.md)（项目型 · 应用）

### 第四部分 优化篇

**第九章 让助手更准、更可靠**

- [x] [第一节 查询理解优化：口语改写与问题分解](./docs/chapter9/27_opt_query.md)（项目型 · 查询理解）
- [x] [第二节 索引优化：上下文增强与父子块](./docs/chapter9/28_opt_index.md)（项目型 · 索引增强）
- [x] [第三节 Agentic RAG：多跳推理、时效判断与计算工具](./docs/chapter9/29_opt_agent.md)（项目型 · 智能体）
- [x] [第四节 GraphRAG：法条引用与废止关系图谱](./docs/chapter9/30_opt_graph.md)（项目型 · 图谱）
- [x] [第五节 工程化：缓存、可观测性与安全防护（选修）](./docs/chapter9/31_opt_production.md)（项目型 · 工程化）

## 综合项目设计

- **项目名称**：劳动法问答助手
- **要解决的问题**：普通劳动者遇到试用期、加班、裁员、社保等问题时，想知道“法律到底怎么规定”。这个助手只依据官方发布的法规原文作答，每个结论都标出具体法条，查不到依据时明确说“不知道”，并能识别已经废止或被新规替代的条款。
- **典型请求**（项目各节和优化篇始终用这 5 个请求展示效果）：
  1. 加班费怎么算？周末加班和法定节假日加班有什么区别？——口语和法条用词不同：法条写的是“延长工作时间”“工资报酬”，考验语义检索与混合检索。
  2. 试用期公司可以随便辞退我吗？——答案分散在《劳动合同法》第二十一、三十九、四十条，考验多条证据的召回与综合。
  3. 公司裁员，我在这里工作了 3 年 8 个月，能拿多少经济补偿？——要串起裁员条件、补偿情形和计算标准，再做一次计算。
  4. 公司让我签了“自愿放弃缴纳社保”的协议，这个协议有效吗？——依据是 2025 年 9 月 1 日起施行的劳动争议司法解释（二），在模型训练截止之后。
  5. 我退休后被原单位返聘，加班有加班费吗？——依据是 2026 年 7 月 1 日起施行的《超龄劳动者基本权益保障暂行规定》，要再跳到《劳动法》第四十四条，还要避开已经废止的旧条款（司法解释（一）第三十二条第一款）。
- **数据**：19 份劳动相关的法律、行政法规、司法解释和部门规章的官方文本，规划估算约 8.5 万字、约 800 条；第八章第一节实测可获取 18 份，共 791 条、条文约 7.9 万字；第八章第二节补上第 10 份的来源后，19 份全部解析完成，共 807 条记录（800 条条文、6 条附录附件、1 篇整篇的决定）。依据《著作权法》第五条，法律、法规和司法解释等文件不适用著作权保护。数据从允许自动访问的中国人大网、中国政府网、最高人民法院网站和司法部国家行政法规库获取，清洗后随仓库提供。详见 [data/README.md](./data/README.md)。

```mermaid
flowchart LR
    subgraph offline["离线建库"]
        S[官方法规页面] --> P[数据准备<br/>解析 · 清洗 · 按条切分]
        P --> I[索引构建<br/>bge-m3 向量 + BM25]
        I --> DB[(Milvus Lite)]
    end
    subgraph online["在线问答"]
        Q[用户问题] --> R[检索<br/>条号直达 · 混合检索 · 重排]
        DB --> R
        R --> G[生成<br/>带引用回答 · 证据不足时拒答]
        G --> A[回答 + 法条出处]
    end
    E[评估<br/>评测集 · 指标 · 基线对比] -.-> R
    E -.-> G
```

| 模块 | 职责 | 用到的知识节 | 实现在哪一节 |
|---|---|---|---|
| 数据准备 | 获取官方页面并解析 HTML；清洗；按编、章、节、条解析结构；生成带元数据（法规名、条号、章节、效力级别、施行日期、时效）的条文 | 04、05 | 21 |
| 索引构建 | 用 bge-m3 生成向量；在 Milvus Lite 中建立“稠密向量 + BM25”双路索引和标量字段；支持重建与增量更新 | 06、07、08、09 | 22 |
| 检索 | 条号直达、元数据过滤、混合检索（RRF 融合）、bge-reranker 重排、扩展为完整条文 | 09、10、12、13 | 23 |
| 生成 | 控制上下文预算；生成带条号引用的回答并校验引用；证据不足时拒答；流式输出 | 14 | 24 |
| 评估 | 维护评测集；计算检索指标（Hit@k、MRR）和生成指标（忠实度、引用准确率）；与“不检索”“整部法律塞进上下文”两种基线对比 | 16、17 | 25 |
| 应用 | 命令行和 Gradio 界面；多轮对话中的问题改写；集中配置 | 03、15 | 26 |
| 查询理解（优化篇） | 把口语改写成法律用语；HyDE；把复杂问题分解成子问题 | 11、12 | 27 |
| 索引增强（优化篇） | 给条文块补上“所属法规 + 章节”上下文；父子块 | 13 | 28 |
| 智能体（优化篇） | 用 LangGraph 实现路由、“检索 → 判断 → 改写”循环、时效判断，以及经济补偿和退休年龄计算工具 | 18 | 29 |
| 图谱（优化篇） | 根据法条中的明确引用（如“依照本法第四十七条”）和修订、废止关系建图，做图扩展检索 | 19 | 30 |
| 工程化（选修） | 缓存、链路追踪、提示注入防护、数据增量更新 | 14 | 31 |

项目没有用到或只部分用到的知识点及覆盖方式：

- **ANN 索引原理（07）**：项目只有约 800 条数据，暴力检索也足够快；07 用节内小实战（FAISS 对比 Flat、IVF、HNSW 的召回率和速度）覆盖，22 节只讲索引类型怎么选。
- **Text2SQL（12）**：项目问答不需要；12 用节内小实战（法规元数据表 + SQLite）覆盖。
- **RAGAS（17）**：项目评估以手写指标为主（含义清楚，对本地小模型更稳定），25 节再接入 RAGAS 做对照。
- **多模态 RAG**（图片表格、扫描件、ColPali 等）：只在 04 讲思路和工具选择，不展开实战。项目中延迟退休对照表在官方网页上是图片，29 节改为把官方规则实现成计算工具，并用对照表中的若干行校验。
- **嵌入和重排模型的微调**：需要标注数据和 GPU，只在 06、10 列为扩展阅读。

## 目录结构

```text
rag-tutorial/
├── docs/            # 讲解文章（docsify 站点）
├── code/            # 各节示例代码，按章放在 code/C<章号>/；code/project/ 是综合项目
├── data/            # 示例数据，来源和许可见 data/README.md
├── pyproject.toml   # 各节示例的依赖（uv 管理，uv.lock 锁定版本）
├── .env.example     # 模型服务配置模板
└── README.md
```

## 环境准备

```bash
# 1. 安装 uv（https://docs.astral.sh/uv/）和 Ollama（https://ollama.com/download）
# 2. 下载本地模型
ollama pull qwen3:8b          # 生成模型，约 5.2 GB
ollama pull bge-m3            # 嵌入模型，约 1.2 GB
# 3. 安装依赖，准备配置
uv sync
cp .env.example .env          # 改用云端服务时，再修改 .env 中的地址、密钥和模型名
```

- Ollama 按显存大小决定默认上下文长度，显存不足 24 GiB 时只有 4k token。提示词超出后会被截到一半左右，而且不报错。调大和检查的方法见[第一章第二节](./docs/chapter1/02_minimal_rag.md)的“把上下文窗口调大”。
- 第三章第一节另用一个 46 MB 的嵌入模型 all-minilm 作对照（`ollama pull all-minilm`），只在这一节用到，不需要时可以用 `ollama rm all-minilm` 删除。
- 第二章第一节的 OCR 模型直接打包在 `rapidocr` 安装包里，`uv sync` 时一起安装；该节的示例脚本第一次运行时要访问 www.gov.cn 下载一个网页。
- 重排模型 `BAAI/bge-reranker-v2-m3`（约 2.3 GB）在第四章第二节从 ModelScope 下载。下载速度因网络而异：规划时 ModelScope 很快、hf-mirror.com 很慢；写第四章第二节时正好相反。两处的模型文件完全相同（SHA256 一致），一处慢时可以换另一处，方法见第四章第二节第四部分。
- 综合项目有自己独立的依赖（`code/project/` 里单独的 uv 环境），运行方法见 [code/project/README.md](./code/project/README.md)。

关键依赖版本：写到对应小节时用 `uv add --bounds exact` 固定。规划阶段已安装并用小实验跑通的版本是：`openai==3.60.0`、`numpy==2.5.5`、`langchain==1.5.2`、`langchain-core==1.8.5`、`langchain-text-splitters==1.2.0`、`langchain-ollama==1.2.0`、`langchain-openai==1.8.5`、`langchain-milvus==0.4.0`、`pymilvus==3.0.3`、`milvus-lite==3.2.2`、`jieba==0.42.1`、`sentence-transformers==6.3.0`。`langgraph`、`bm25s`、`ragas` 等其余依赖到对应小节再验证。

## 本地阅读

教程正文是一个 docsify 静态站点，即 `docs/` 目录，不需要构建，也不需要安装任何依赖。进入项目根目录后执行：

```bash
python3 -m http.server 3000 -d docs   # 以 docs/ 为根目录启动本地静态文件服务
```

然后用浏览器打开 http://localhost:3000 ，按左侧目录阅读。在终端按 `Ctrl+C` 停止服务。

- **用系统自带的 Python 即可**：Python 3.7 及以上版本都支持 `-d` 参数，不必进入 uv 环境。Windows 上命令可能是 `python` 或 `py`。
- **修改后刷新即可看到**：浏览器直接渲染 `docs/` 下的 Markdown。`docs/index.html` 已配置成每次加载 Markdown 前先向服务器确认有没有更新，改完文档刷新页面就能看到。如果你在加入这项配置之前就打开过站点，需要强制刷新一次，让浏览器换上新的 `index.html`：macOS 按 `Cmd+Shift+R`，Windows 和 Linux 按 `Ctrl+Shift+R`。
- **端口被占用时换一个**：启动时报 `Address already in use`（macOS 上完整报错是 `OSError: [Errno 48] Address already in use`），说明 3000 端口已被占用，可能是你之前启动的服务还在运行。这时换个端口，例如执行 `python3 -m http.server 8080 -d docs`，再打开 http://localhost:8080 。
- **第一次打开需要联网**：docsify、Mermaid、KaTeX 等脚本从 jsDelivr CDN 加载。
- **代码链接指向 GitHub**：站点以 `docs/` 为根目录，访问不到上一级的 `code/` 和 `data/`，所以文中的“完整代码”等链接都指向 [GitHub 仓库](https://github.com/hiyishui/rag-tutorial) `main` 分支上的文件。刚写完、还没推送的文件，推送之后链接才能打开。

## 默认假设

规划时你没有指定、由我采用的假设，确认大纲时可以一并修改：

- **教程目录**：`./rag-tutorial/`，远程仓库是 https://github.com/hiyishui/rag-tutorial 。文档中指向代码和数据的链接使用 GitHub 上 `main` 分支的绝对地址。
- **模型服务**：默认用本机 Ollama 的 OpenAI 兼容接口，生成用 `qwen3:8b`（默认关闭思考模式，以降低延迟），嵌入用 `bge-m3`。改用 DeepSeek、通义千问、OpenAI 等云端服务时，只需修改 `.env` 中的 `OPENAI_BASE_URL`、`OPENAI_API_KEY`、`MODEL_NAME` 等变量。
- **框架选择**：手写部分只用 `openai` SDK 和 `numpy`。落地部分用 LangChain 1.x（`langchain-core`、`langchain-text-splitters`、`langchain-ollama` / `langchain-openai`、`langchain-milvus`）和 LangGraph 1.x。不使用已经停止维护的 `langchain-community`；必须用到的旧组件（如 `EnsembleRetriever`）从 `langchain-classic` 引入，并注明它是旧接口。
- **向量库**：Milvus Lite 3.x，`pip` 安装即可，不需要 Docker；同一套 API 可以切换到 Docker 部署的 Milvus。
- **重排模型**：`BAAI/bge-reranker-v2-m3`，用 `sentence-transformers` 在本机运行。Ollama 目前没有重排接口。
- **项目领域**：中国劳动法规问答。项目只用于学习 RAG 技术，回答不构成法律意见；法规以官方发布的标准文本为准。
- **数据获取**：国家法律法规数据库（flk.npc.gov.cn）的 robots.txt 禁止自动化采集，所以不从它抓取，改用中国人大网、中国政府网、最高人民法院网站上的同一份官方文本。《劳动合同法》（2012 修正）在这些站点上没有合并后的全文，用中国人大网的 2007 年原文，按中国政府网发布的 2012 年修改决定替换第五十七、六十三、六十六、九十二条得到，做法写进 data/README.md。
- **评测集**：手工编写，加上模型辅助生成、再逐条对照原文核对，约 50 题，覆盖单条事实、口语表达、多条综合、计算、新规与时效、无答案六类。

## 验证环境

规划阶段的可行性验证在以下环境完成，各节写完后在这里补充：

- 操作系统：macOS 27.2.1（Apple M4 Pro，24 GB 内存）
- 语言版本：Python 3.12.16（uv 0.13.9 管理）
- 模型服务：Ollama 0.40.18；`qwen3:8b`（Q4_K_M，默认 Modelfile）、`bge-m3`
- 关键依赖：见“环境准备”中的版本列表
- 第一章第一节：`openai==3.60.0`、`python-dotenv==1.2.4`；`MODEL_NAME=qwen3:8b`，`REASONING_EFFORT=none`
- 第一章第二节：另加 `numpy==2.5.5`；在 Ollama 默认上下文窗口（4096）和 `OLLAMA_CONTEXT_LENGTH=16384` 两种设置下都运行过环境检查，Modelfile 方式（`num_ctx 16384`）也验证过
- 第一章第三节：另加 `langchain==1.5.2`、`langchain-core==1.8.5`、`langchain-openai==1.8.5`（`langgraph==1.2.24` 作为依赖安装）；智能体示例在思考模式关闭（`REASONING_EFFORT=none`）和打开（留空）两种设置下都运行过
- 第二章第一节：另加 `beautifulsoup4==4.15.0`、`trafilatura==2.4.0`、`pypdf==7.2.0`、`pypdfium2==5.15.2`、`rapidocr==3.10.0`、`onnxruntime==1.32.0`、`python-docx==1.2.0`（`pillow==13.0.0`、`opencv-python-headless==5.1.0.95` 等作为依赖安装）；OCR 只用 CPU；示例网页于 2026-11-30 下载，清空 `data/C2/cache/` 后按文档顺序完整运行过一遍
- 第二章第二节：另加 `langchain-text-splitters==1.2.0`；嵌入截断的实验在 Ollama 0.40.18 默认设置下进行（bge-m3 实际每次最多处理 2048 个 token），换用其他版本或设置时，截断位置可能不同
- 第三章第一节：没有新增 Python 依赖；对照模型 `all-minilm:latest`（46 MB，384 维）；耗时数据来自本机，每次运行略有不同
- 第三章第二节：另加 `faiss-cpu==1.16.0`；10 万、50 万规模的实验用程序生成的 1024 维向量（固定随机种子）；建索引用 14 个线程，查询限定 1 个线程逐条计时；HNSW 多线程建图，每次运行的召回率会有零点零几的差别
- 第三章第三节：另加 `pymilvus==3.0.3`、`milvus-lite==3.2.2`、`langchain-milvus==0.4.0`（`grpcio==1.85.4`、`pyarrow==26.0.1`、`pandas==3.1.1` 等作为依赖安装）；Milvus Lite 3.x 是纯 Python 实现，示例数据库在 `data/C3/laws.db`（运行时生成，不提交）
- 第四章第一节：另加 `jieba==0.42.1`（Milvus Lite 的中文分词也用它）；Milvus Lite 3.2.2 返回的 BM25 分数带负号；手写 BM25 与 Milvus 的结果在 24 个问题上逐题核对一致
- 第四章第二节：另加 `sentence-transformers==6.3.0`、`modelscope==1.40.3`（`torch==2.15.0`、`transformers==5.24.1` 等作为依赖安装）；重排模型 `BAAI/bge-reranker-v2-m3`（模型文件 2,271,071,852 字节，SHA256 `d9e3e081…5286`），在 Apple 芯片的 GPU（MPS）上运行；大模型重排用 `qwen3:8b`，关闭思考模式
- 第四章第三节：不新增依赖；改写、多查询、HyDE、问题分解都用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考模式），本机多次运行生成的内容一致
- 第四章第四节：不新增依赖；Text2SQL 用 Python 自带的 `sqlite3`（SQLite 3.53.1）；结构化输出用 Ollama OpenAI 兼容接口的 `response_format`（JSON Schema）；Milvus Lite 3.2.2 不支持过滤模板（`filter_params`），过滤条件直接写值
- 第四章第五节：不新增依赖；`data/C4/article_questions.json` 由 `qwen3:8b` 生成（141 次调用，本机 159 秒），重新生成的内容可能不同
- 第五章第一节：不新增依赖；代码在 `code/C5/`，复用第四章的检索代码；生成用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考模式），流式输出用 OpenAI 客户端的 `stream=True` 和 LangChain 的 `stream`
- 第五章第二节：`langgraph==1.2.24` 写进 `pyproject.toml`（第一章第三节已作为依赖安装，版本不变）；追问改写和生成用 `qwen3:8b`；多轮对话里前一轮回答的细微差别会进入历史，长对话各轮的 token 数每次运行略有出入
- 第六章第一节：不新增依赖；代码在 `code/C6/`，生成和评判都用 `qwen3:8b`（`temperature=0`、`seed=42`）；评判关闭思考时 82 个回答约 94 秒，`reasoning_effort=medium` 打开思考时约 745 秒，两次运行的评判结果相同；生成的回答缓存在 `data/C6/cache/`（不提交），作者标注所对照的回答存在 `data/C6/faithfulness_labels.json`
- 第六章第二节：另加 `ragas==0.4.4`（`instructor==1.18.0`、`datasets==5.2.0`、`langchain-community==0.4.2` 等作为依赖安装，`jiter` 由 0.19.0 换成 0.18.0，第五章的脚本复查运行正常）；评判模型 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考），调用结果用 `DiskCacheBackend` 缓存在 `data/C6/cache/ragas_llm/`（不提交）；首次批量评估 37 题三个指标本机 798 秒
- 第七章第一节：不新增依赖；代码在 `code/C7/`；智能体用 LangChain 的 `create_agent`（`ChatOpenAI` 接 Ollama 的 `qwen3:8b`，`temperature=0`、`seed=42`），工作流用 LangGraph；四种做法的对比结果缓存在 `data/C7/cache/`（不提交）；打开思考的智能体两次运行写出的检索词不同，有资料外数字的题分别是 5 道和 4 道
- 第七章第二节：另加 `networkx==3.7` 写进 `pyproject.toml`（此前已作为 ragas 和 torch 的依赖安装，版本不变）；代码在 `code/C7/`；实体抽取、社区摘要、map 和 reduce 都用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考），Louvain 用 `seed=42`；实体和社区摘要存在 `data/C7/entities.json`、`data/C7/community_summaries.json`，四种做法的对比和练习 3 的结果缓存在 `data/C7/cache/`（不提交）；对比重跑一次结果相同，社区摘要重写一次有 3/20 段不同
- 第八章第一节：综合项目在 `code/project/` 用 `uv init --bare --no-workspace --python 3.12` 单独建环境，依赖 `openai==3.60.0`、`python-dotenv==1.2.4`、`beautifulsoup4==4.15.0`（与根目录版本相同）；2026-12-01 下载 19 个页面用时约 25 秒，三个站点的 robots.txt 都允许访问这些页面；闭卷回答用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考），5 个请求共约 78 秒
- 第八章第二节：综合项目新增依赖 `pypdf==7.2.0`（与根目录版本相同）；第 10 份的来源改为司法部国家行政法规库的 PDF（robots.txt 返回 404，按 RFC 9309 视为不限制），2026-12-01 下载用时 1.8 秒；`build-data` 解析 20 个页面用时 0.3 秒，得到 807 条记录，六项检查全部通过
- 第八章第三节：综合项目新增 `pymilvus==3.0.3`、`milvus-lite==3.2.2`、`jieba==0.42.1`（与根目录版本相同）；嵌入模型 `bge-m3`，807 条算向量约 16 秒，最长一条检索文字 490 个 token；Milvus Lite 3.2.2 的 BM25 统计量不覆盖整个集合（建库后再 upsert 或 insert 的记录另算一套，分数会失真，手算核对一致），所以增量更新时只重算变了的向量、整体重写集合；数据库 `data/project/laws.db` 运行时生成，不提交
- 第八章第四节：综合项目新增 `sentence-transformers==6.3.0`、`modelscope==1.40.3`（`torch==2.15.0`、`transformers==5.24.1` 等作为依赖安装，与根目录相同）；重排模型 `BAAI/bge-reranker-v2-m3` 在 Apple 芯片的 GPU（MPS）上运行，20 条候选约 0.6 秒，每启动一次命令要重新加载模型（本机 6–25 秒）；典型请求的 12 条依据，前 5 条找到 6 条
- 第八章第五节：综合项目没有新增依赖；生成用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考），本机 Ollama 的上下文窗口为默认的 4096；19 个问题平均每题约 3 秒（含检索），提示词 310–1140 个 token；同样的提示词和资料重跑，回答几乎总是一字不差（第八章第六节前后跑了五遍评测集，有一遍 1 个回答多了一个空格）
- 第八章第六节：综合项目没有新增依赖；评测集 50 题，`main.py evaluate` 每题约 4 秒；`25_generation.py` 第一次运行约 41 分钟，其中整部法律用 Ollama 的 `/api/chat` 把窗口调到 16384，模型占用从 5.1 GB 涨到 7.0 GB；`25_faithfulness.py` 约 25 分钟，评判的窗口为 8192；取 10 条时有一题陷入重复，`generate` 因此加了 `max_tokens=2048`；本机开着系统代理，运行前要设 `NO_PROXY=localhost,127.0.0.1`；练习 3 在根目录环境用 `ragas==0.4.4`，输出上限调到 2048，约 7 分钟
- 第八章第七节：综合项目新增 `gradio==6.32.0`（`gradio-client==2.7.2`、`fastapi==0.165.0`、`uvicorn==0.55.0`、`httpx==0.29.0` 等作为依赖安装）；追问改写和生成用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考，改写的输出上限 200 个 token）；多轮评测 6 段对话、12 个追问，`26_dialogues.py` 第一次运行约 5 分钟；网页用 `gradio_client` 测试，流式显示的时间每次运行略有不同；截图用 Playwright 在临时环境里驱动本机的 Chrome，不属于项目依赖
- 第九章第一节：综合项目没有新增依赖；改写、HyDE、分解和“模型写的用语”都用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考，输出上限 300 个 token），平均每题 0.6、1.4、0.7 秒，结果缓存在 `data/project/cache/27_transforms.json`；对照表 `data/project/glossary.json` 由作者编写（15 个法律用语、22 种口语说法），写好后在第六章评测集的 36 题上检验，没有再改；`config.QUERY_MODE` 默认 `"none"`，第八章各节的输出都是这样得到的
- 第九章第二节：综合项目没有新增依赖；说明由 `qwen3:8b` 读整部法规后生成（`temperature=0`、`seed=42`，关闭思考，用 Ollama 自己的接口把窗口调到 16384），同一部法规的条文连着生成，复用相同的提示词开头，807 条共 30 分钟，每条中位数 2.1 秒，存在 `data/project/contexts.jsonl`；三个对比索引建在 `data/project/cache/28_*.db`（不提交），不影响主索引；父块实验的窗口为 8192，每题约 13 秒
- 第九章第三节：综合项目新增 `langgraph==1.2.24`（`langchain-core==1.8.5` 等作为依赖安装，与根目录相同）；规划、判断、生成都用 `qwen3:8b`（`temperature=0`、`seed=42`，关闭思考），规划和判断的输出用 JSON Schema 约束；工作流每题调用 3 次模型，平均 8.3 秒；退休时间工具的规则按延迟退休办法所附的对照表核对，作者抄录的 24 行存在 `data/project/retirement_table.json`；助手的默认做法不变，工作流由 `main.py agent` 调用
- 第九章第四节：综合项目新增 `networkx==3.7`（此前已作为 torch 的依赖安装，与根目录相同）；引用与废止关系图由 `modules/graph.py` 从 `laws.jsonl` 建，不到 1 秒，不存文件；两种补条文的做法各生成 50 个回答，生成同第八章第五节，缓存在 `data/project/cache/30_*.json`；助手的默认做法不变，`main.py graph` 查关系
- 第九章第五节：综合项目没有新增依赖，答案缓存用 Python 自带的 `sqlite3`（`data/project/cache/answers.sqlite`），追踪记录写进 `data/project/cache/traces.jsonl`，都不提交；生成用 `qwen3:8b`（同第八章第五节），服务加了防护时在系统提示词后多一条要求；攻击题 `data/project/attacks.json` 由作者编写；实验结果缓存在 `data/project/cache/31_*.json`；助手的默认做法不变，`main.py service` 打开这几样

## 参考资料

规划阶段用来确定知识点、技术选型和项目设计的主要资料；各节引用的资料列在各节末尾。

**论文与技术报告**

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, 2020. https://arxiv.org/abs/2005.11401
- Gao et al., *Retrieval-Augmented Generation for Large Language Models: A Survey*, 2023–2024. https://arxiv.org/abs/2312.10997
- Cormack, Clarke, Büttcher, *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods*, SIGIR 2009. https://cormack.uwaterloo.ca/cormacksigir09-rrf.pdf
- Chen et al., *M3-Embedding*（BGE-M3）, 2024. https://arxiv.org/abs/2402.03216
- Liu et al., *Lost in the Middle: How Language Models Use Long Contexts*, TACL 2024. https://arxiv.org/abs/2307.03172
- Es et al., *RAGAS: Automated Evaluation of Retrieval Augmented Generation*, 2023. https://arxiv.org/abs/2309.15217
- Asai et al., *Self-RAG*, 2023. https://arxiv.org/abs/2310.11511 ；Yan et al., *Corrective Retrieval Augmented Generation*, 2024. https://arxiv.org/abs/2401.15884
- Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*, 2024. https://arxiv.org/abs/2404.16130 ；Han et al., *RAG vs. GraphRAG: A Systematic Evaluation and Key Insights*, 2025. https://arxiv.org/abs/2502.11371
- Magesh et al., *Hallucination-Free? Assessing the Reliability of Leading AI Legal Research Tools*, 2024（法律 RAG 工具仍有 17%–33% 的幻觉率）. https://arxiv.org/abs/2405.20362
- Anthropic, *Introducing Contextual Retrieval*, 2024. https://www.anthropic.com/research/contextual-retrieval

**官方文档**

- LangChain v1 迁移指南 https://docs.langchain.com/oss/python/migrate/langchain-v1 ；Retrieval（2-Step / Agentic / Hybrid RAG）https://docs.langchain.com/oss/python/deepagents/retrieval ；Improve retrieval quality https://docs.langchain.com/oss/python/langchain/retrieval-optimization
- LangGraph：Build a custom RAG agent https://docs.langchain.com/oss/python/langgraph/agentic-rag
- Ollama：OpenAI compatibility https://docs.ollama.com/api/openai-compatibility ；Context length https://docs.ollama.com/context-length
- Milvus：Milvus Lite https://milvus.io/docs/milvus_lite.md ；Jieba tokenizer https://milvus.io/docs/jieba-tokenizer.md
- RAGAS https://docs.ragas.io/en/latest/

**数据与法规**

- 《中华人民共和国著作权法》（2020 修正）第五条 https://www.ncac.gov.cn/xxfb/flfg/flfg_532/202103/t20210309_50530.html
- 国家法律法规数据库 robots.txt（禁止自动化采集）https://flk.npc.gov.cn/robots.txt

**同类教程**

- Datawhale all-in-rag https://github.com/datawhalechina/all-in-rag （CC BY-NC-SA 4.0）：参考了它的课程组织方式，没有复用其内容
