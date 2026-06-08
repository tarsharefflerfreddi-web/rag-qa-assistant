# 📚 RAG 知识库问答系统

上传文档（PDF/TXT/MD），自动切分向量化，基于 LLM 智能问答。

## 技术栈

| 组件 | 技术选型 |
|------|---------|
| 框架 | LangChain（文档加载、切分、检索链） |
| 后端 | FastAPI |
| 向量数据库 | Chroma（本地持久化） |
| LLM | OpenAI / 兼容 API |
| 前端 | Streamlit |
| 文档解析 | PyPDF / Unstructured |

## 项目结构

```
rag-qa-assistant/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py              # FastAPI 主入口
│   │   ├── config.py            # 配置管理
│   │   ├── models.py            # Pydantic 数据模型
│   │   ├── document_loader.py   # 文档加载（PDF/TXT/MD）
│   │   ├── text_splitter.py     # 文本切分
│   │   ├── vector_store.py      # Chroma 向量存储
│   │   └── retriever.py         # RAG 检索问答链
│   ├── requirements.txt
│   └── uploads/                 # 上传文档存储
├── frontend/
│   └── app.py                   # Streamlit UI
├── .env.example
└── README.md
```

## 快速开始

### 1. 安装依赖

```bash
# 后端
cd backend
pip install -r requirements.txt

# 前端（单独的虚拟环境或全局）
pip install streamlit requests
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env，填入你的 LLM API Key
```

### 3. 启动服务

```bash
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

看到 `Uvicorn running on http://0.0.0.0:8000` 就说明后端就绪了。

另开一个终端启动前端：

```bash
cd rag-qa-assistant
.\backend\venv\Scripts\activate
pip install -r frontend/requirements.txt
streamlit run frontend/app.py
```

### 4. 使用

1. 打开浏览器访问 Streamlit 界面（默认 http://localhost:8501）
2. 上传 PDF/TXT/MD 文档
3. 等待自动处理（加载 → 切分 → 向量化）
4. 在问答框输入问题

## API 文档

启动后端后访问 `http://localhost:8000/docs` 查看 Swagger 文档。

| 端点 | 方法 | 说明 |
|------|------|------|
| `/upload` | POST | 上传文档 |
| `/upload/batch` | POST | 批量上传 |
| `/query` | POST | 问答查询 |
| `/status` | GET | 系统状态 |
| `/clear` | POST | 清空知识库 |

## 亮点

- ✅ **完整 RAG 流程**：文档加载 → 切分 → 向量化 → 检索 → LLM 生成
- ✅ **生产级 FastAPI**：异步处理、CORS、Swagger 文档
- ✅ **Chroma 本地持久化**：无需外部数据库，重启不丢数据
- ✅ **Streamlit 前端**：开箱即用，可做 Demo 演示
- ✅ **模块化设计**：每层独立，便于扩展（加 rerank / 混合检索 / 多轮对话）
