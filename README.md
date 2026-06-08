# RAG 知识库问答系统

一个基于 FastAPI、Streamlit、LangChain 和 ChromaDB 的本地知识库问答应用。支持多会话知识库、PDF/TXT/Markdown 文档、混合检索、流式回答、来源引用和对话历史。

## 功能特性

- 多会话管理，每个会话拥有独立的文档、向量库、配置和对话历史
- 支持 PDF、TXT、Markdown 文档上传与删除
- BGE 向量检索 + BM25 关键词检索 + RRF 排名融合
- 流式生成回答，并展示引用来源和相关度
- 可调节 temperature、top_k、上下文窗口和历史记录开关
- SQLite 保存会话、文档元数据和消息历史
- ChromaDB 在本地持久化向量数据

## 技术栈

| 模块 | 技术 |
| --- | --- |
| 后端 | FastAPI、SQLAlchemy |
| 前端 | Streamlit |
| RAG | LangChain |
| 大模型 | OpenAI API 或兼容接口 |
| Embedding | `BAAI/bge-small-zh-v1.5` |
| 检索 | ChromaDB、BM25、RRF |
| 文档解析 | PyPDF |
| 数据存储 | SQLite |

## 项目结构

```text
rag-qa-assistant/
├── backend/
│   ├── app/
│   │   ├── services/            # 会话与文档服务
│   │   ├── main.py              # FastAPI 入口
│   │   ├── config.py            # 环境变量与路径配置
│   │   ├── db.py                # SQLite 数据模型
│   │   ├── document_loader.py   # 文档加载
│   │   ├── keyword_search.py    # BM25 与 RRF
│   │   ├── retriever.py         # 检索与回答生成
│   │   └── vector_store.py      # ChromaDB 向量存储
│   └── requirements.txt
├── frontend/
│   ├── app.py                   # Streamlit 界面
│   └── requirements.txt
├── test-docs/                   # 示例文档
├── .env.example                 # 环境变量模板
└── README.md
```

## 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/tarsharefflerfreddi-web/rag-qa-assistant.git
cd rag-qa-assistant
```

### 2. 创建虚拟环境并安装依赖

Windows PowerShell：

```powershell
python -m venv backend/venv
.\backend\venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

macOS / Linux：

```bash
python3 -m venv backend/venv
source backend/venv/bin/activate
pip install -r backend/requirements.txt
pip install -r frontend/requirements.txt
```

首次运行时会下载本地 Embedding 模型，请预留一些时间和磁盘空间。

### 3. 配置环境变量

Windows PowerShell：

```powershell
Copy-Item .env.example .env
```

macOS / Linux：

```bash
cp .env.example .env
```

编辑 `.env`，至少填写以下配置：

```dotenv
LLM_API_KEY=your_api_key_here
LLM_API_BASE=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
```

也可以使用任何兼容 OpenAI API 格式的模型服务，并同步修改接口地址和模型名称。

### 4. 启动后端

在项目根目录执行：

```powershell
cd backend
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

后端启动后，可访问：

- API 状态：<http://localhost:8000/status>
- Swagger 文档：<http://localhost:8000/docs>

### 5. 启动前端

另开一个终端，在项目根目录激活同一个虚拟环境后执行：

```powershell
streamlit run frontend/app.py
```

浏览器通常会自动打开 <http://localhost:8501>。

## 环境变量

| 变量 | 说明 | 默认值 |
| --- | --- | --- |
| `LLM_API_KEY` | 大模型服务 API Key | 空 |
| `LLM_API_BASE` | OpenAI 兼容接口地址 | `https://api.openai.com/v1` |
| `LLM_MODEL` | 模型名称 | `gpt-4o-mini` |
| `LLM_TEMPERATURE` | 生成温度 | `0.1` |
| `CHUNK_SIZE` | 文档分块大小 | `500` |
| `CHUNK_OVERLAP` | 分块重叠大小 | `100` |
| `TOP_K` | 默认检索数量 | `4` |
| `HOST` | 后端监听地址 | `0.0.0.0` |
| `PORT` | 后端端口 | `8000` |
| `API_BASE` | 前端访问的后端地址 | `http://localhost:8000` |

当前 Embedding 模型在后端固定为 `BAAI/bge-small-zh-v1.5`，在本地运行，不需要 Embedding API Key。

## 主要 API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `POST` | `/sessions` | 创建会话 |
| `GET` | `/sessions` | 获取会话列表 |
| `PATCH` | `/sessions/{session_id}` | 更新会话 |
| `DELETE` | `/sessions/{session_id}` | 删除会话 |
| `GET/PATCH` | `/sessions/{session_id}/config` | 获取或更新会话配置 |
| `POST` | `/sessions/{session_id}/upload` | 上传文档 |
| `GET` | `/sessions/{session_id}/documents` | 获取文档列表 |
| `DELETE` | `/sessions/{session_id}/documents/{doc_id}` | 删除文档 |
| `POST` | `/sessions/{session_id}/reindex` | 重新建立索引 |
| `POST` | `/sessions/{session_id}/query` | 流式问答 |
| `GET` | `/sessions/{session_id}/history` | 获取对话历史 |
| `GET` | `/status` | 获取服务状态 |

## 数据与隐私

以下内容只应保存在本机，已经通过 `.gitignore` 排除：

- `.env` 和 `.env.local`
- `backend/data/`
- `backend/uploads/`
- `backend/chroma_db/`
- `backend/.model_cache/`
- `backend/venv/`
- `.idea/`、`.vscode/` 和 `__pycache__/`

不要把真实 API Key 写入源码、README、`.env.example` 或 Git 提交历史。如果密钥曾经公开，应立即在服务商控制台撤销并重新生成。

## License

发布或复用项目前，请根据你的需要添加合适的开源许可证。
