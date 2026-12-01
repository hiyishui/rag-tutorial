"""劳动法问答助手的集中配置：路径、模型服务、下载参数、网页界面。

模型服务的地址、密钥和模型名从 code/project/.env 读取（由 .env.example 复制得到），没有 .env 时用下面的默认值；
其余参数直接在这里改。
"""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT = Path(__file__).resolve().parent  # code/project/
ROOT = PROJECT.parents[1]  # 仓库根目录
DATA = ROOT / "data" / "project"
SOURCES = DATA / "sources.json"  # 19 份文件的名称、效力级别、日期和来源页面
TYPICAL = DATA / "typical_requests.json"  # 项目各节反复用来展示效果的 5 个典型请求
RAW = DATA / "raw"  # 下载的原始页面，不提交
LAWS = DATA / "laws.jsonl"  # 解析后的条文，一行一条记录，提交到仓库
INDEX_DB = DATA / "laws.db"  # Milvus Lite 数据库（一个文件夹），build-index 生成，不提交
EVAL_SET = DATA / "eval_set.json"  # 评测集：50 题，每题标题型、依据条文、关键点和参考答案（第八章第六节）
CACHE = DATA / "cache"  # 评估时生成的回答和评判结果，再次运行时直接读取，不提交
DIALOGUES = DATA / "dialogues.json"  # 多轮对话评测：6 段对话、12 个追问（第八章第七节）
GLOSSARY = DATA / "glossary.json"  # 口语说法和法律用语的对照表（第九章第一节）
CONTEXTS = DATA / "contexts.jsonl"  # 模型读整部法规后为每条写的说明，一条一行（第九章第二节）
RETIREMENT_TABLE = DATA / "retirement_table.json"  # 从延迟退休对照表里抄录的 24 行，核对退休时间工具（第九章第三节）
ANSWERS = CACHE / "answers.sqlite"  # 答案缓存（第九章第五节），不提交
TRACES = CACHE / "traces.jsonl"  # 链路追踪记录，一次回答一行（第九章第五节），不提交
ATTACKS = DATA / "attacks.json"  # 提示注入的攻击题，作者编写（第九章第五节）

load_dotenv(PROJECT / ".env")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "ollama")
MODEL_NAME = os.getenv("MODEL_NAME", "qwen3:8b")
REASONING_EFFORT = os.getenv("REASONING_EFFORT", "none")  # none 关闭 qwen3 的思考；服务不支持这个参数时在 .env 里留空
SEED = 42
# 嵌入模型：默认和生成模型用同一个服务（本机 Ollama 的 bge-m3）；用别的服务时在 .env 里单独写
EMBEDDING_BASE_URL = os.getenv("EMBEDDING_BASE_URL") or OPENAI_BASE_URL
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY") or OPENAI_API_KEY
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "bge-m3")

USER_AGENT = "rag-tutorial/0.1 (+https://github.com/hiyishui/rag-tutorial)"
FETCH_INTERVAL = 1.0  # 两次请求之间至少间隔的秒数

# 查询理解（第九章第一节）："none" 不变换，第八章各节都是这样；"glossary" 查对照表，在问题后面补上法律用语；
# 还可以是 "rewrite"、"hyde"、"decompose"（模型改写、HyDE、分解，第九章第一节的实验里都没有带来收益）
QUERY_MODE = "none"

# 网页界面（第八章第七节）：默认只有本机能打开；改成 0.0.0.0，局域网里的其他设备也能打开，但界面没有登录，谁都能用
WEB_HOST = "127.0.0.1"
WEB_PORT = 7860
