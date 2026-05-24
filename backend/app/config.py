"""RAG 知识库问答系统 - 配置"""

import os
from pathlib import Path

from dotenv import load_dotenv

# 自动加载项目根目录的 .env 文件
load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

# HuggingFace 镜像加速
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"


# 项目根目录
BASE_DIR = Path(__file__).resolve().parent.parent

# 数据库配置
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DATA_DIR}/sessions.db")

# 上传目录
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

# 向量数据库持久化目录
CHROMA_PERSIST_DIR = BASE_DIR / "chroma_db"
CHROMA_PERSIST_DIR.mkdir(exist_ok=True)

# 支持的文档格式
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# LLM 配置（通过环境变量覆盖）
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_API_BASE = os.getenv("LLM_API_BASE", "https://api.openai.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

# Embedding 配置
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

# 分块配置
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# 检索配置
TOP_K = int(os.getenv("TOP_K", "4"))

# FastAPI 配置
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
