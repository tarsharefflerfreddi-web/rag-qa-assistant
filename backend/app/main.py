"""RAG 知识库问答系统 - FastAPI 主入口（多会话版）"""

import json
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session as DBSession

from app.db import init_db, get_db, MessageModel
from app.models import (
    SessionCreate, SessionConfig, SessionStatus, SessionListResponse,
    UploadResponse, QueryRequest, QueryResponse,
    DocumentInfo, DocumentListResponse,
    MessageResponse, HistoryResponse, StatusResponse, ErrorResponse,
)
from app.services.session_service import (
    create_session, list_sessions, get_session_status,
    rename_session, delete_session,
    update_session_config, get_session_config,
    add_message, get_history,
)
from app.services.document_service import (
    list_session_documents, upload_document_to_session, delete_document,
)
from app.vector_store import get_document_count as vs_document_count
from app.retriever import query as rag_query

app = FastAPI(
    title="RAG 知识库问答系统",
    description="多会话 RAG — 每个会话独立知识库、独立历史记录",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _warm_up():
    init_db()
    from app.vector_store import _get_embeddings
    _get_embeddings()


# ── 会话管理 ──────────────────────────────────────────

@app.post("/sessions", response_model=SessionStatus)
def api_create_session(body: SessionCreate, db: DBSession = Depends(get_db)):
    s = create_session(db, body.name)
    return SessionStatus(
        id=s.id, name=s.name, collection_name=s.collection_name,
        document_count=0, chunk_count=0, config=SessionConfig(),
        created_at=s.created_at.isoformat(), updated_at=s.updated_at.isoformat(),
    )


@app.get("/sessions", response_model=SessionListResponse)
def api_list_sessions(db: DBSession = Depends(get_db)):
    sessions = list_sessions(db)
    return SessionListResponse(sessions=sessions)


@app.get("/sessions/{session_id}", response_model=SessionStatus)
def api_get_session(session_id: str, db: DBSession = Depends(get_db)):
    s = get_session_status(db, session_id)
    if not s:
        raise HTTPException(status_code=404, detail="会话不存在")
    return s


@app.patch("/sessions/{session_id}")
def api_rename_session(session_id: str, name: str, db: DBSession = Depends(get_db)):
    if not rename_session(db, session_id, name):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


@app.delete("/sessions/{session_id}")
def api_delete_session(session_id: str, db: DBSession = Depends(get_db)):
    if not delete_session(db, session_id):
        raise HTTPException(status_code=404, detail="会话不存在")
    return {"ok": True}


# ── 会话配置 ──────────────────────────────────────────

@app.get("/sessions/{session_id}/config", response_model=SessionConfig)
def api_get_config(session_id: str, db: DBSession = Depends(get_db)):
    return get_session_config(db, session_id)


@app.patch("/sessions/{session_id}/config", response_model=SessionConfig)
def api_update_config(session_id: str, config: SessionConfig, db: DBSession = Depends(get_db)):
    if not update_session_config(db, session_id, config):
        raise HTTPException(status_code=404, detail="会话不存在")
    return get_session_config(db, session_id)


# ── 文档管理 ──────────────────────────────────────────

@app.get("/sessions/{session_id}/documents", response_model=DocumentListResponse)
def api_list_docs(session_id: str, db: DBSession = Depends(get_db)):
    docs = list_session_documents(db, session_id)
    return DocumentListResponse(documents=[
        DocumentInfo(
            id=d.id, filename=d.filename, file_size=d.file_size,
            chunk_count=d.chunk_count, file_type=d.file_type,
            uploaded_at=d.uploaded_at.isoformat(),
        )
        for d in docs
    ])


@app.post("/sessions/{session_id}/upload", response_model=UploadResponse)
async def api_upload(session_id: str, file: UploadFile = File(...), db: DBSession = Depends(get_db)):
    doc = upload_document_to_session(db, session_id, file)
    return UploadResponse(
        filename=doc.filename, file_size=doc.file_size,
        chunk_count=doc.chunk_count, message=f"已处理，{doc.chunk_count} 个文档块",
    )


@app.delete("/sessions/{session_id}/documents/{doc_id}")
def api_delete_doc(session_id: str, doc_id: str, db: DBSession = Depends(get_db)):
    if not delete_document(db, session_id, doc_id):
        raise HTTPException(status_code=404, detail="文档不存在")
    return {"ok": True}


# ── 问答 ──────────────────────────────────────────────

@app.post("/sessions/{session_id}/query", response_model=QueryResponse)
def api_query(session_id: str, req: QueryRequest, db: DBSession = Depends(get_db)):
    # 如果知识库不为空才检查
    from app.services.session_service import get_session
    session = get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")

    chunk_count = vs_document_count(session.collection_name)
    if chunk_count == 0:
        raise HTTPException(status_code=400, detail="知识库为空，请先上传文档")

    config = get_session_config(db, session_id)
    raw_history = get_history(db, session_id, limit=config.context_window * 4)
    history = [{"role": m.role, "content": m.content} for m in raw_history]

    answer, sources = rag_query(
        collection_name=session.collection_name,
        question=req.question,
        config=config,
        chat_history=history,
    )

    add_message(db, session_id, "user", req.question)
    add_message(db, session_id, "assistant", answer, sources)

    from app.models import DocumentChunk
    return QueryResponse(
        answer=answer,
        sources=[DocumentChunk(**s) for s in sources],
    )


# ── 历史 ──────────────────────────────────────────────

@app.get("/sessions/{session_id}/history", response_model=HistoryResponse)
def api_get_history(session_id: str, limit: int = Query(default=50, le=200), db: DBSession = Depends(get_db)):
    msgs = get_history(db, session_id, limit=limit)
    return HistoryResponse(messages=msgs)


# ── 状态 ──────────────────────────────────────────────

@app.get("/status", response_model=StatusResponse)
def api_status(session_id: Optional[str] = Query(default=None), db: DBSession = Depends(get_db)):
    if session_id:
        from app.services.session_service import get_session
        s = get_session(db, session_id)
        if not s:
            raise HTTPException(status_code=404, detail="会话不存在")
        count = vs_document_count(s.collection_name)
        return StatusResponse(chunk_count=count, collection_name=s.collection_name)
    return StatusResponse(chunk_count=0, collection_name="")
