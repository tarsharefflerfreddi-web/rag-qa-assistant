"""RAG 知识库问答系统 - FastAPI 主入口"""

import uuid
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.config import UPLOAD_DIR, SUPPORTED_EXTENSIONS
from app.models import (
    UploadResponse,
    QueryRequest,
    QueryResponse,
    DocumentChunk,
    StatusResponse,
    ErrorResponse,
)
from app.document_loader import load_document, is_supported_file
from app.text_splitter import split_documents
from app.vector_store import add_documents, similarity_search, get_document_count, clear_all
from app.retriever import query as rag_query

app = FastAPI(
    title="RAG 知识库问答系统",
    description="上传文档 → 自动切分向量化 → 基于 LLM 问答",
    version="1.0.0",
)


@app.on_event("startup")
def _warm_up():
    """启动时预加载 embedding 模型，避免首次请求超时"""
    from app.vector_store import _get_embeddings
    _get_embeddings()

# CORS 配置（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/status", response_model=StatusResponse)
async def get_status():
    """获取系统状态"""
    chunk_count = get_document_count()
    return StatusResponse(
        document_count=0,
        chunk_count=chunk_count,
        collection_name="rag_knowledge_base",
    )


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    上传文档并自动处理

    支持格式：PDF、TXT、MD
    流程：上传 → 保存 → 加载 → 切分 → 向量化存储
    """
    # 验证文件格式
    if not is_supported_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {file.filename}，支持: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    # 保存上传文件
    file_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{file.filename}"
    content = await file.read()
    file_path.write_bytes(content)

    try:
        # 加载文档
        documents = load_document(file_path)
        if not documents:
            raise HTTPException(status_code=400, detail="文档内容为空")

        # 切分文档
        chunks = split_documents(documents)

        # 向量化存储
        chunk_count = add_documents(chunks)

        return UploadResponse(
            filename=file.filename,
            file_size=len(content),
            chunk_count=chunk_count,
            message=f"文档已处理完成，共切分为 {chunk_count} 个文档块",
        )

    except Exception as e:
        # 清理失败的文件
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"文档处理失败: {str(e)}")


@app.post("/upload/batch", response_model=list[UploadResponse])
async def upload_documents(files: list[UploadFile] = File(...)):
    """
    批量上传文档
    """
    results = []
    errors = []

    for file in files:
        try:
            result = await upload_document(file)
            results.append(result)
        except HTTPException as e:
            errors.append({"file": file.filename, "error": e.detail})

    if errors and not results:
        raise HTTPException(status_code=400, detail=f"所有文件处理失败: {errors}")

    return results


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    基于知识库回答问题

    流程：向量检索 → 构建上下文 → LLM 生成回答
    """
    chunk_count = get_document_count()
    if chunk_count == 0:
        raise HTTPException(
            status_code=400,
            detail="知识库为空，请先上传文档",
        )

    answer, sources = rag_query(request.question, top_k=request.top_k)

    return QueryResponse(
        answer=answer,
        sources=[
            DocumentChunk(content=s["content"], score=s["score"], source=s["source"])
            for s in sources
        ],
    )


@app.post("/clear", response_model=dict)
async def clear_knowledge_base():
    """清空知识库"""
    clear_all()
    return {"message": "知识库已清空"}


if __name__ == "__main__":
    import uvicorn
    from app.config import HOST, PORT

    uvicorn.run(app, host=HOST, port=PORT)
