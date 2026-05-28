"""RAG 知识库问答系统 - Streamlit 前端（多会话版）"""

import os
import re
import json
import requests
import streamlit as st

st.set_page_config(
    page_title="RAG 知识库问答",
    page_icon="📚",
    layout="wide",
)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")


# ── 自定义 CSS ──────────────────────────────────────────

def inject_custom_css():
    st.markdown("""<style>
    /* ============================================
       Sidebar — Dark Navy Theme
       ============================================ */
    [data-testid="stSidebar"] {
        background: #0b1120 !important;
        border-right: 1px solid #1e293b !important;
    }
    [data-testid="stSidebar"] * {
        color: #cbd5e1 !important;
    }
    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #f1f5f9 !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: #1e293b !important;
    }
    [data-testid="stSidebar"] button {
        background: #131b2e !important;
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
        font-size: 0.875rem !important;
        transition: all 0.15s ease;
    }
    [data-testid="stSidebar"] button:hover {
        background: #1a2540 !important;
        border-color: #3b82f6 !important;
    }
    [data-testid="stSidebar"] button[kind="primary"],
    [data-testid="stSidebar"] [data-testid="baseButton-primary"] {
        background: #3b82f6 !important;
        border-color: #3b82f6 !important;
        color: #fff !important;
    }
    [data-testid="stSidebar"] button[kind="primary"]:hover {
        background: #2563eb !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3);
    }
    [data-testid="stSidebar"] input[type="text"],
    [data-testid="stSidebar"] textarea {
        background: #131b2e !important;
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
        color: #cbd5e1 !important;
        font-size: 0.875rem !important;
    }
    [data-testid="stSidebar"] input[type="text"]:focus {
        border-color: #3b82f6 !important;
        box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.15) !important;
        outline: none !important;
    }
    [data-testid="stSidebar"] .stExpander {
        background: #131b2e !important;
        border: 1px solid #1e293b !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"] {
        background: #131b2e !important;
        border: 2px dashed #1e293b !important;
        border-radius: 8px !important;
    }
    [data-testid="stSidebar"] [data-testid="stFileUploader"]:hover {
        border-color: #3b82f6 !important;
    }
    [data-testid="stSidebar"] .stAlert {
        border-radius: 8px !important;
        font-size: 0.85rem !important;
    }

    /* ============================================
       Citation Badges — .source-badge
       ============================================ */
    .source-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 22px;
        height: 22px;
        padding: 0 5px;
        background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%);
        color: #ffffff !important;
        font-size: 0.75rem;
        font-weight: 600;
        border-radius: 9999px;
        text-decoration: none !important;
        vertical-align: baseline;
        margin: 0 1px;
        cursor: pointer;
        box-shadow: 0 1px 3px rgba(99, 102, 241, 0.3);
        line-height: 22px;
    }
    .source-badge:hover {
        background: linear-gradient(135deg, #818cf8 0%, #6366f1 100%);
        transform: scale(1.1);
        box-shadow: 0 3px 8px rgba(99, 102, 241, 0.4);
        text-decoration: none !important;
    }

    /* ============================================
       Source Reference Cards — .source-card
       ============================================ */
    .source-card {
        margin-bottom: 12px;
        padding: 14px 16px;
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        box-shadow: 0 1px 2px rgba(0,0,0,0.05);
        position: relative;
        overflow: hidden;
    }
    .source-card:hover {
        border-color: #2563eb;
        box-shadow: 0 4px 6px rgba(0,0,0,0.07);
    }
    .source-card::before {
        content: '';
        position: absolute;
        left: 0; top: 0; bottom: 0;
        width: 3px;
        background: #2563eb;
        border-radius: 0 3px 3px 0;
    }
    .source-card-header {
        display: flex;
        align-items: center;
        gap: 8px;
        margin-bottom: 8px;
        flex-wrap: wrap;
    }
    .source-card-badge {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        min-width: 24px;
        height: 24px;
        background: #dbeafe;
        color: #2563eb;
        font-size: 0.75rem;
        font-weight: 700;
        border-radius: 6px;
        padding: 0 5px;
    }
    .source-card-filename {
        font-weight: 600;
        font-size: 0.875rem;
        color: #0f172a;
    }
    .source-card-score {
        display: inline-flex;
        align-items: center;
        font-size: 0.75rem;
        font-weight: 500;
        padding: 2px 8px;
        border-radius: 9999px;
        background: #f1f5f9;
        color: #475569;
        margin-left: auto;
    }
    .source-card-score.high {
        background: #d1fae5;
        color: #065f46;
    }
    .source-card-score.medium {
        background: #fef3c7;
        color: #92400e;
    }
    .source-card-content {
        font-size: 0.85rem;
        color: #475569;
        line-height: 1.6;
        display: -webkit-box;
        -webkit-line-clamp: 4;
        -webkit-box-orient: vertical;
        overflow: hidden;
    }

    /* ============================================
       Source Section
       ============================================ */
    .source-section-divider {
        margin-top: 24px;
        margin-bottom: 16px;
        border: none;
        border-top: 1px solid #e2e8f0;
    }
    .source-section-heading {
        font-size: 0.85rem;
        font-weight: 600;
        color: #475569;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 12px;
    }

    /* ============================================
       Session Meta
       ============================================ */
    .session-meta {
        font-size: 0.75rem;
        color: #64748b;
        margin-top: 2px;
        padding-left: 4px;
    }

    /* ============================================
       Title
       ============================================ */
    .app-title {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        margin-bottom: 0.25rem;
        padding-top: 0;
    }
    .app-subtitle {
        color: #475569;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
        padding-left: 12px;
        border-left: 3px solid #2563eb;
    }

    /* ============================================
       Chat Input
       ============================================ */
    [data-testid="stChatInput"] textarea::placeholder {
        color: #94a3b8 !important;
    }

    /* ============================================
       Alerts
       ============================================ */
    .stAlert {
        border-radius: 10px !important;
    }

    /* ============================================
       Scrollbar
       ============================================ */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: #f8fafc; }
    ::-webkit-scrollbar-thumb { background: #e2e8f0; border-radius: 4px; }
    ::-webkit-scrollbar-thumb:hover { background: #94a3b8; }

    /* ============================================
       Links
       ============================================ */
    a { color: #2563eb !important; text-decoration: none !important; }
    a:hover { color: #1d4ed8 !important; }

    /* ============================================
       Source Section — checkbox hack, hidden until badge click
       ============================================ */
    .source-toggle { display: none; }
    .source-section { display: none; }
    .source-toggle:checked ~ .source-section { display: block; }

    /* ============================================
       Reduced Motion
       ============================================ */
    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            animation-duration: 0.01ms !important;
            transition-duration: 0.01ms !important;
        }
    }
    </style>
    """, unsafe_allow_html=True)


# ── API 工具函数 ──────────────────────────────────────

def api(path: str, method: str = "GET", **kwargs):
    url = f"{API_BASE}{path}"
    kwargs.setdefault("timeout", 60)
    return requests.request(method, url, **kwargs)


# ── 来源引用渲染 ──────────────────────────────────────

def _score_label(score: float) -> str:
    if score >= 0.55:
        return "high"
    elif score >= 0.35:
        return "medium"
    else:
        return "low"


def render_answer_with_citations(answer: str, sources: list[dict]):
    msg_idx = st.session_state.get("_msg_counter", 0)
    st.session_state["_msg_counter"] = msg_idx + 1
    prefix = f"m{msg_idx}"

    pattern = r"\[(\d+)\]"
    parts = re.split(pattern, answer)
    html_parts: list[str] = []
    seen: set[int] = set()
    for part in parts:
        if part.isdigit():
            n = int(part)
            if 1 <= n <= len(sources) and n not in seen:
                html_parts.append(
                    f'<label for="src-{prefix}" class="source-badge" '
                    f'title="{sources[n-1]["source"]}">{n}</label>'
                )
                seen.add(n)
            else:
                html_parts.append(f"[{part}]")
        else:
            html_parts.append(part.replace("\n", "<br>"))

    # 把回答 + 来源区域拼成一段完整 HTML，保证 checkbox ~ source-section 是兄弟元素
    block = (
        f'<div style="line-height:1.85;font-size:0.95rem;">'
        f'{"".join(html_parts)}</div>'
    )

    if sources:
        block += (
            f'<input type="checkbox" id="src-{prefix}" class="source-toggle">'
            f'<div class="source-section">'
            f'<hr class="source-section-divider">'
            f'<div class="source-section-heading">'
            f'<svg width="16" height="16" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
            f'stroke-linejoin="round" style="vertical-align:middle;margin-right:6px;">'
            f'<path d="M4 19.5A2.5 2.5 0 0 1 6.5 17H20"/>'
            f'<path d="M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z"/>'
            f'</svg>'
            f'参考来源</div>'
        )
        for i, s in enumerate(sources, 1):
            score = float(s.get("score", 0))
            score_pct = f"{score:.0%}" if score <= 1 else f"{score:.1f}"
            score_class = _score_label(score)
            block += (
                f'<div class="source-card">'
                f'<div class="source-card-header">'
                f'<span class="source-card-badge">{i}</span>'
                f'<span class="source-card-filename">'
                f'<svg width="14" height="14" viewBox="0 0 24 24" fill="none" '
                f'stroke="currentColor" stroke-width="2" stroke-linecap="round" '
                f'stroke-linejoin="round" style="vertical-align:middle;margin-right:4px;">'
                f'<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
                f'<polyline points="14 2 14 8 20 8"/></svg>'
                f'{s["source"]}</span>'
                f'<span class="source-card-score {score_class}">'
                f'相关度 {score_pct}</span>'
                f'</div>'
                f'<div class="source-card-content">{s["content"]}</div>'
                f'</div>'
            )
        block += '</div>'  # close source-section

    st.html(block)


# ── Session State 初始化 ──────────────────────────────

def init_state():
    defaults = {
        "sessions": [],
        "selected_session_id": None,
        "messages": [],
        "documents": [],
        "_msg_counter": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── 会话侧边栏 ────────────────────────────────────────

def render_sidebar():
    st.header("会话管理")

    try:
        resp = api("/sessions")
        if resp.status_code == 200:
            st.session_state.sessions = resp.json()["sessions"]
    except Exception:
        pass

    sessions = st.session_state.sessions

    with st.expander("+ 新建会话", expanded=len(sessions) == 0):
        name = st.text_input("会话名称", key="new_session_name",
                            placeholder="输入会话名称...")
        if st.button("创建会话", use_container_width=True, disabled=not name):
            try:
                resp = api("/sessions", method="POST", json={"name": name})
                if resp.status_code == 200:
                    sid = resp.json()["id"]
                    st.session_state.selected_session_id = sid
                    st.session_state.messages = []
                    st.session_state.documents = []
                    st.rerun()
            except Exception as e:
                st.error(f"创建失败: {e}")

    if not sessions:
        st.info("暂无会话，请创建一个")
        return

    st.divider()

    st.caption(f"共 {len(sessions)} 个会话")
    for s in sessions:
        is_selected = st.session_state.selected_session_id == s["id"]
        cols = st.columns([4, 1, 1])
        with cols[0]:
            label = f"* {s['name']}" if is_selected else s["name"]
            if st.button(label, key=f"sel_{s['id']}", use_container_width=True,
                         type="primary" if is_selected else "tertiary"):
                st.session_state.selected_session_id = s["id"]
                st.session_state.messages = []
                st.session_state.documents = []
                st.rerun()
        with cols[1]:
            if st.button("✏", key=f"rename_btn_{s['id']}", help="重命名"):
                st.session_state[f"renaming_{s['id']}"] = True
        with cols[2]:
            if st.button("✕", key=f"del_{s['id']}", help="删除"):
                try:
                    api(f"/sessions/{s['id']}", method="DELETE")
                    if st.session_state.selected_session_id == s["id"]:
                        st.session_state.selected_session_id = None
                        st.session_state.messages = []
                    st.rerun()
                except Exception as e:
                    st.error(f"删除失败: {e}")

        if st.session_state.get(f"renaming_{s['id']}"):
            new_name = st.text_input("新名称", value=s["name"],
                                     key=f"rename_input_{s['id']}")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("确认", key=f"rename_ok_{s['id']}"):
                    api(f"/sessions/{s['id']}", method="PATCH",
                        params={"name": new_name})
                    st.session_state.pop(f"renaming_{s['id']}", None)
                    st.rerun()
            with c2:
                if st.button("取消", key=f"rename_cancel_{s['id']}"):
                    st.session_state.pop(f"renaming_{s['id']}", None)
                    st.rerun()

        st.markdown(
            f'<div class="session-meta">'
            f'文档 {s["document_count"]} &middot; 块 {s["chunk_count"]}'
            f'</div>',
            unsafe_allow_html=True,
        )


# ── 文档管理面板 ──────────────────────────────────────

def render_document_panel():
    sid = st.session_state.selected_session_id
    if not sid:
        return

    st.divider()
    st.subheader("文档管理")

    uploaded_files = st.file_uploader(
        "追加文档（支持 PDF / TXT / MD）",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"upload_{sid}",
    )
    if uploaded_files and st.button("上传处理", key=f"upload_btn_{sid}",
                                    use_container_width=True):
        for f in uploaded_files:
            try:
                resp = api(
                    f"/sessions/{sid}/upload", method="POST",
                    files={"file": (f.name, f.getvalue(), f.type)},
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"已上传 {data['filename']} — {data['chunk_count']} 块")
                else:
                    st.error(f"{f.name}: {resp.text[:100]}")
            except Exception as e:
                st.error(f"{f.name}: {e}")
        st.rerun()

    try:
        resp = api(f"/sessions/{sid}/documents")
        if resp.status_code == 200:
            docs = resp.json()["documents"]
            if docs:
                st.caption(f"已上传 {len(docs)} 个文档：")
            for d in docs:
                cols = st.columns([5, 1])
                with cols[0]:
                    st.text(
                        f"{d['filename']} "
                        f"({d['chunk_count']} 块, {d['file_size']}B)"
                    )
                with cols[1]:
                    if st.button("✕", key=f"del_doc_{d['id']}",
                                 help="删除此文档"):
                        api(f"/sessions/{sid}/documents/{d['id']}",
                            method="DELETE")
                        st.rerun()
            # 重建索引按钮
            if docs and st.button("🔄 重建索引", key=f"reindex_{sid}",
                                  use_container_width=True,
                                  help="删除旧向量库后全量重新索引所有文档"):
                with st.spinner("正在重建索引..."):
                    resp = api(f"/sessions/{sid}/reindex", method="POST")
                    if resp.status_code == 200:
                        data = resp.json()
                        st.success(f"索引已重建 — {data['chunk_count']} 块")
                        st.rerun()
                    else:
                        st.error(f"重建失败: {resp.text[:100]}")
    except Exception:
        pass


# ── 会话设置面板 ──────────────────────────────────────

def render_settings():
    sid = st.session_state.selected_session_id
    if not sid:
        return

    st.divider()
    with st.expander("会话设置"):
        try:
            resp = api(f"/sessions/{sid}/config")
            if resp.status_code != 200:
                return
            config = resp.json()
        except Exception:
            return

        new_temp = st.slider(
            "温度 (Temperature)", 0.0, 1.0,
            float(config["temperature"]), 0.05,
            help="越高回答越随机，越低越确定",
        )
        new_topk = st.slider(
            "检索数量 (Top-K)", 1, 20,
            int(config["top_k"]), 1,
            help="每次检索返回的文档片段数",
        )
        new_ctx = st.slider(
            "上下文窗口", 0, 10,
            int(config["context_window"]), 1,
            help="注入 LLM 的历史对话轮数，0 为不注入",
        )
        new_use_hist = st.toggle(
            "使用对话历史",
            value=bool(config["use_history"]),
            help="让 LLM 记住之前的对话内容",
        )
        new_stream = st.toggle(
            "流式输出",
            value=bool(config.get("stream", True)),
            help="答案逐字输出（SSE），关闭后等待完整结果一次性返回",
        )

        if st.button("保存设置", use_container_width=True):
            new_config = {
                "temperature": new_temp,
                "top_k": new_topk,
                "context_window": new_ctx,
                "use_history": new_use_hist,
                "stream": new_stream,
            }
            api(f"/sessions/{sid}/config", method="PATCH", json=new_config)
            st.success("已保存")
            st.rerun()


# ── 聊天区 ────────────────────────────────────────────

def render_chat():
    st.header("问答")

    sid = st.session_state.selected_session_id

    if not sid:
        st.info("请在左侧创建一个会话开始")
        return

    if not st.session_state.messages:
        try:
            resp = api(f"/sessions/{sid}/history", params={"limit": 50})
            if resp.status_code == 200:
                st.session_state.messages = resp.json()["messages"]
        except Exception:
            pass

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("sources"):
                render_answer_with_citations(msg["content"], msg["sources"])
            else:
                st.markdown(msg["content"])

    if question := st.chat_input("输入你的问题，例如「请假流程是什么？」「怎么申请OA账号？」"):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # 读取流式配置
        use_stream = False
        try:
            resp = api(f"/sessions/{sid}/config")
            if resp.status_code == 200:
                use_stream = resp.json().get("stream", True)
        except Exception:
            pass

        with st.chat_message("assistant"):
            if use_stream:
                # 流式模式
                placeholder = st.empty()
                full_answer = ""
                sources = []
                try:
                    resp = requests.post(
                        f"{API_BASE}/sessions/{sid}/query",
                        json={"question": question, "top_k": 4, "stream": True},
                        stream=True, timeout=120,
                    )
                    if resp.status_code == 200:
                        for line in resp.iter_lines():
                            if line and line.startswith(b"data: "):
                                data = json.loads(line[6:])
                                if "token" in data:
                                    full_answer += data["token"]
                                    placeholder.markdown(full_answer + "▌")
                                elif "done" in data:
                                    sources = data.get("sources", [])
                                    placeholder.empty()
                                    render_answer_with_citations(full_answer, sources)
                                elif "error" in data:
                                    st.error(f"请求失败: {data['error']}")
                    else:
                        st.error(f"查询失败: {resp.text[:200]}")
                except requests.exceptions.ConnectionError:
                    st.error("后端服务未连接")
                except Exception as e:
                    st.error(f"请求失败: {e}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": full_answer,
                    "sources": sources,
                })
            else:
                # 非流式模式
                with st.spinner("思考中..."):
                    try:
                        resp = api(
                            f"/sessions/{sid}/query", method="POST",
                            json={"question": question, "top_k": 4},
                        )
                        if resp.status_code == 200:
                            result = resp.json()
                            sources = result.get("sources", [])
                            render_answer_with_citations(result["answer"], sources)
                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": result["answer"],
                                "sources": sources,
                            })
                        else:
                            try:
                                detail = resp.json().get("detail", resp.text[:200])
                            except Exception:
                                detail = resp.text[:200] or f"HTTP {resp.status_code}"
                            st.error(f"查询失败: {detail}")
                    except requests.exceptions.ConnectionError:
                        st.error("后端服务未连接")
                    except Exception as e:
                        st.error(f"请求失败: {e}")


# ── 主入口 ────────────────────────────────────────────

def main():
    init_state()
    inject_custom_css()

    st.markdown(
        '<h1 class="app-title">RAG 知识库问答系统</h1>'
        '<p class="app-subtitle">多会话 &middot; 独立知识库 &middot; 对话历史记录</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        render_sidebar()

    if st.session_state.selected_session_id:
        with st.sidebar:
            render_document_panel()
            render_settings()

    render_chat()


if __name__ == "__main__":
    main()
