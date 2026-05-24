"""会话管理服务"""

import json
from sqlalchemy.orm import Session as DBSession

from app.db import SessionModel, MessageModel
from app.models import SessionStatus, SessionConfig, MessageResponse, DocumentChunk
from app.vector_store import get_document_count


def _session_to_status(s: SessionModel) -> SessionStatus:
    config = json.loads(s.config_json) if s.config_json else {}
    return SessionStatus(
        id=s.id,
        name=s.name,
        collection_name=s.collection_name,
        document_count=len(s.documents),
        chunk_count=s.chunk_count,
        config=SessionConfig(**config) if config else SessionConfig(),
        created_at=s.created_at.isoformat(),
        updated_at=s.updated_at.isoformat(),
    )


def create_session(db: DBSession, name: str) -> SessionModel:
    import uuid
    session = SessionModel(
        name=name,
        collection_name=f"session_{uuid.uuid4().hex[:12]}",
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    return session


def list_sessions(db: DBSession) -> list[SessionStatus]:
    sessions = db.query(SessionModel).order_by(SessionModel.updated_at.desc()).all()
    return [_session_to_status(s) for s in sessions]


def get_session(db: DBSession, session_id: str) -> SessionModel | None:
    return db.query(SessionModel).filter(SessionModel.id == session_id).first()


def get_session_status(db: DBSession, session_id: str) -> SessionStatus | None:
    s = get_session(db, session_id)
    return _session_to_status(s) if s else None


def update_session_chunk_count(db: DBSession, session_id: str):
    s = get_session(db, session_id)
    if s:
        s.chunk_count = get_document_count(s.collection_name)
        db.commit()


def rename_session(db: DBSession, session_id: str, name: str) -> bool:
    s = get_session(db, session_id)
    if not s:
        return False
    s.name = name
    db.commit()
    return True


def update_session_config(db: DBSession, session_id: str, config: SessionConfig) -> bool:
    s = get_session(db, session_id)
    if not s:
        return False
    s.config_json = config.model_dump_json()
    db.commit()
    return True


def get_session_config(db: DBSession, session_id: str) -> SessionConfig:
    s = get_session(db, session_id)
    if not s or not s.config_json:
        return SessionConfig()
    data = json.loads(s.config_json)
    return SessionConfig(**data)


def delete_session(db: DBSession, session_id: str) -> bool:
    from app.vector_store import delete_collection
    import shutil
    from pathlib import Path
    from app.config import UPLOAD_DIR

    s = get_session(db, session_id)
    if not s:
        return False
    delete_collection(s.collection_name)
    session_upload_dir = Path(UPLOAD_DIR) / session_id
    if session_upload_dir.exists():
        shutil.rmtree(str(session_upload_dir))
    db.delete(s)
    db.commit()
    return True


def add_message(db: DBSession, session_id: str, role: str, content: str, sources: list | None = None) -> MessageModel:
    msg = MessageModel(
        session_id=session_id,
        role=role,
        content=content,
        sources_json=json.dumps(sources, ensure_ascii=False) if sources else None,
    )
    db.add(msg)
    db.commit()
    db.refresh(msg)
    return msg


def get_history(db: DBSession, session_id: str, limit: int = 50) -> list[MessageResponse]:
    msgs = (
        db.query(MessageModel)
        .filter(MessageModel.session_id == session_id)
        .order_by(MessageModel.created_at.desc())
        .limit(limit)
        .all()
    )
    result = []
    for m in reversed(msgs):
        sources = None
        if m.sources_json:
            try:
                raw = json.loads(m.sources_json)
                sources = [DocumentChunk(**s) for s in raw]
            except (json.JSONDecodeError, TypeError):
                pass
        result.append(MessageResponse(
            id=m.id,
            role=m.role,
            content=m.content,
            sources=sources,
            created_at=m.created_at.isoformat(),
        ))
    return result
