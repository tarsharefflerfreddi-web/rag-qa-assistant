"""文档管理服务"""

import json
import uuid
from pathlib import Path

from sqlalchemy.orm import Session as DBSession
from fastapi import UploadFile, HTTPException

from app.db import DocumentModel
from app.config import UPLOAD_DIR, SUPPORTED_EXTENSIONS
from app.vector_store import add_documents, delete_documents_by_filter, get_document_count
from app.document_loader import load_document, is_supported_file
from app.text_splitter import split_documents
from .session_service import update_session_chunk_count, get_session


def _session_upload_dir(session_id: str) -> Path:
    d = UPLOAD_DIR / session_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def list_session_documents(db: DBSession, session_id: str) -> list[DocumentModel]:
    return db.query(DocumentModel).filter(DocumentModel.session_id == session_id).all()


def upload_document_to_session(
    db: DBSession, session_id: str, file: UploadFile
) -> DocumentModel:
    if not is_supported_file(file.filename):
        raise HTTPException(
            status_code=400,
            detail=f"不支持的文件格式: {file.filename}，支持: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    session = get_session(db, session_id)
    if not session:
        raise HTTPException(status_code=404, detail="会话不存在")

    ext = Path(file.filename).suffix.lower()
    stored_name = f"{uuid.uuid4().hex}_{file.filename}"
    file_path = _session_upload_dir(session_id) / stored_name

    content = file.file.read()
    file_path.write_bytes(content)

    try:
        documents = load_document(file_path)
        if not documents:
            raise HTTPException(status_code=400, detail="文档内容为空")

        chunks = split_documents(documents)

        for chunk in chunks:
            chunk.metadata["session_id"] = session_id
            chunk.metadata["document_id"] = stored_name

        chunk_count = add_documents(session.collection_name, chunks)

        doc = DocumentModel(
            session_id=session_id,
            filename=file.filename,
            stored_path=str(file_path),
            file_size=len(content),
            chunk_count=chunk_count,
            file_type=ext.lstrip("."),
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)

        update_session_chunk_count(db, session_id)
        return doc

    except HTTPException:
        raise
    except Exception as e:
        if file_path.exists():
            file_path.unlink()
        raise HTTPException(status_code=500, detail=f"文档处理失败: {e}")


def delete_document(db: DBSession, session_id: str, doc_id: str) -> bool:
    session = get_session(db, session_id)
    if not session:
        return False

    doc = (
        db.query(DocumentModel)
        .filter(DocumentModel.id == doc_id, DocumentModel.session_id == session_id)
        .first()
    )
    if not doc:
        return False

    stored_name = Path(doc.stored_path).name
    delete_documents_by_filter(session.collection_name, {"document_id": stored_name})

    if Path(doc.stored_path).exists():
        Path(doc.stored_path).unlink()

    db.delete(doc)
    db.commit()

    update_session_chunk_count(db, session_id)
    return True
