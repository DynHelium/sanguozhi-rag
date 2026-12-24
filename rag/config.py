"""集中读取配置. 所有路径相对仓库根目录, 不写死任何机器上的绝对路径."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))  # 可在 .env 里设 DATA_DIR, 把数据目录放到仓库外
INDEX_DIR = DATA_DIR / "index"

# 大模型调用 (rag/llm.py; 启动检查和记账见 rag/calls.py); 检索和检索评测不用这几项
LLM_BACKEND = os.getenv("LLM_BACKEND", "openai")
LLM_BASE_URL = "https://openrouter.ai/api/v1"  # openai 后端固定走 OpenRouter: 暂时不支持本地模型 (不再从 .env 读; 要恢复见 rag/calls.py 开头)
LLM_API_KEY = os.getenv("OPENROUTER_API_KEY") or os.getenv("LLM_API_KEY", "")  # OpenRouter 的 key: 两个变量都认 (.env.example 用 LLM_API_KEY), 两个都填时用 OPENROUTER_API_KEY
FLASH_MODEL = "deepseek/deepseek-v4.1-flash-1214"
FLASH_PROVIDER = "deepinfra"
LLM_MODEL = os.getenv("LLM_MODEL", FLASH_MODEL)
LLM_REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-m3")
