# 劳动法问答助手

《RAG 从入门到进阶》第三、四部分的综合项目：只依据官方发布的法规原文回答劳动问题，每个结论标出具体法条，查不到依据时明确说不知道，并能识别已经废止或被新规替代的条款。设计和讲解见[第八章第一节 项目背景与架构](../../docs/chapter8/20_project_architecture.md)。

## 环境

项目有自己独立的依赖（用 `uv init --no-workspace` 创建，和教程根目录的环境互不影响），所有命令都在本目录下运行：

```bash
cd code/project
uv sync                      # 安装依赖
cp .env.example .env         # 只有调用模型的命令需要；改用云端服务时修改其中的地址、密钥和模型名
```

调用模型的命令需要本机 Ollama 已拉取 `qwen3:8b`，和教程前面各章相同。

## 命令

```bash
uv run python main.py fetch        # 下载 18 份文件的 19 个官方页面，缓存到 data/project/raw/（约 25 秒）
uv run python main.py survey       # 概览语料：每份文件的正文容器、条数、条号写法、章节层级和字数
uv run python main.py closed-book  # 不检索，直接把 5 个典型请求交给模型（约 1.5 分钟）
```

后面各节会陆续加上建库、问答、评估和 Web 界面等命令。

## 目录

```text
code/project/
├── main.py                      # 命令行入口
├── config.py                    # 集中配置：路径、模型服务、下载参数
├── modules/
│   ├── data_preparation.py      # 数据准备：获取页面、定位正文、概览（第八章第一节）；按条解析与元数据（第八章第二节）
│   └── llm.py                   # 调用生成模型
├── exercises/                   # 各节练习的参考答案
├── .env.example
├── pyproject.toml
└── uv.lock
```

数据在仓库根目录的 `data/project/`：`sources.json` 是 19 份文件的名称、效力级别、日期和来源页面，`typical_requests.json` 是项目各节用来展示效果的 5 个典型请求，`raw/` 是下载的原始页面（不提交）。来源与许可见 [data/README.md](../../data/README.md)。
