"""RAG 知识库问答系统 - Pydantic 模型"""

from typing import Optional
from pydantic import BaseModel, Field


# --- 文档块 / 来源 ---

class DocumentChunk(BaseModel):
    content: str
    score: float
    source: str


class SourceRef(BaseModel):
    content: str
    score: float
    source: str


# --- 查询 ---

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: Optional[int] = Field(default=4, ge=1, le=20)
    stream: bool = Field(default=False)


class QueryResponse(BaseModel):
    answer: str
    sources: list[DocumentChunk]


# --- 会话 ---

class SessionCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)


class SessionConfig(BaseModel):
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    top_k: int = Field(default=4, ge=1, le=20)
    context_window: int = Field(default=3, ge=0, le=10)
    use_history: bool = Field(default=True)
    stream: bool = Field(default=True)


class SessionStatus(BaseModel):
    id: str
    name: str
    collection_name: str
    document_count: int
    chunk_count: int
    config: SessionConfig
    created_at: str
    updated_at: str


class SessionListResponse(BaseModel):
    sessions: list[SessionStatus]


# --- 文档 ---

class DocumentInfo(BaseModel):
    id: str
    filename: str
    file_size: int
    chunk_count: int
    file_type: str
    uploaded_at: str


class DocumentListResponse(BaseModel):
    documents: list[DocumentInfo]


class UploadResponse(BaseModel):
    filename: str
    file_size: int
    chunk_count: int
    message: str


# --- 消息 ---

class MessageResponse(BaseModel):
    id: int
    role: str
    content: str
    sources: Optional[list[DocumentChunk]] = None
    created_at: str


class HistoryResponse(BaseModel):
    messages: list[MessageResponse]


# --- 状态 ---

class StatusResponse(BaseModel):
    chunk_count: int
    collection_name: str


class ErrorResponse(BaseModel):
    detail: str
