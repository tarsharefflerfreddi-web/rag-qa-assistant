"""RAG 知识库问答系统 - Pydantic 模型"""

from pydantic import BaseModel, Field
from typing import Optional


class UploadResponse(BaseModel):
    """上传文档后返回"""

    filename: str
    file_size: int
    chunk_count: int
    message: str


class QueryRequest(BaseModel):
    """用户提问请求"""

    question: str = Field(..., min_length=1, description="用户问题")
    top_k: Optional[int] = Field(default=4, ge=1, le=20, description="检索文档数")


class DocumentChunk(BaseModel):
    """检索到的文档片段"""

    content: str
    score: float
    source: str


class QueryResponse(BaseModel):
    """问答响应"""

    answer: str
    sources: list[DocumentChunk]


class StatusResponse(BaseModel):
    """系统状态"""

    document_count: int
    chunk_count: int
    collection_name: str


class ErrorResponse(BaseModel):
    """错误响应"""

    detail: str
