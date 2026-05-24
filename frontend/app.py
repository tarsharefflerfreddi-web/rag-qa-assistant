"""RAG 知识库问答系统 - Streamlit 前端（多会话版）"""

import os
import re
import requests
import streamlit as st

st.set_page_config(
    page_title="RAG 知识库问答",
    page_icon="📚",
    layout="wide",
)

API_BASE = os.getenv("API_BASE", "http://localhost:8000")


# ── API 工具函数 ──────────────────────────────────────

def api(path: str, method: str = "GET", **kwargs):
    url = f"{API_BASE}{path}"
    kwargs.setdefault("timeout", 60)
    return requests.request(method, url, **kwargs)


# ── 来源引用渲染 ──────────────────────────────────────

def render_answer_with_citations(answer: str, sources: list[dict]):
    pattern = r"\[(\d+)\]"
    parts = re.split(pattern, answer)
    html_parts = []
    seen = set()
    for part in parts:
        if part.isdigit():
            n = int(part)
            if 1 <= n <= len(sources) and n not in seen:
                html_parts.append(
                    f'<a href="#source-{n}" class="source-badge" '
                    f'title="{sources[n-1]["source"]}">{n}</a>'
                )
                seen.add(n)
            else:
                html_parts.append(f"[{part}]")
        else:
            html_parts.append(part.replace("\n", "<br>"))
    st.html(f'<div style="line-height:1.8">{"".join(html_parts)}</div>')

    if sources:
        st.divider()
        st.caption("📎 参考来源")
        for i, s in enumerate(sources, 1):
            st.html(
                f'<div id="source-{i}" style="margin-bottom:12px;padding:8px;'
                f'border-left:3px solid #1a73e8;background:#f8f9fa;border-radius:4px">'
                f'<b>[{i}]</b> 📄 {s["source"]} '
                f'<span style="color:#888">(相关度: {s["score"]})</span><br>'
                f'<span style="color:#555;font-size:0.9em">{s["content"]}</span></div>'
            )


# ── Session State 初始化 ──────────────────────────────

def init_state():
    defaults = {
        "sessions": [],
        "selected_session_id": None,
        "messages": [],
        "documents": [],
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ── 会话侧边栏 ────────────────────────────────────────

def render_sidebar():
    st.header("📄 会话管理")

    # 加载会话列表
    try:
        resp = api("/sessions")
        if resp.status_code == 200:
            st.session_state.sessions = resp.json()["sessions"]
    except Exception:
        pass

    sessions = st.session_state.sessions

    # 新建会话
    with st.expander("➕ 新建会话", expanded=len(sessions) == 0):
        name = st.text_input("会话名称", key="new_session_name")
        if st.button("创建", use_container_width=True, disabled=not name):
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

    # 会话列表
    st.caption(f"共 {len(sessions)} 个会话")
    for s in sessions:
        is_selected = st.session_state.selected_session_id == s["id"]
        cols = st.columns([4, 1, 1])
        with cols[0]:
            label = f"**{s['name']}**" if is_selected else s["name"]
            if st.button(label, key=f"sel_{s['id']}", use_container_width=True,
                         type="primary" if is_selected else "tertiary"):
                st.session_state.selected_session_id = s["id"]
                st.session_state.messages = []
                st.session_state.documents = []
                st.rerun()
        with cols[1]:
            if st.button("✏️", key=f"rename_btn_{s['id']}", help="重命名"):
                st.session_state[f"renaming_{s['id']}"] = True
        with cols[2]:
            if st.button("🗑️", key=f"del_{s['id']}", help="删除"):
                try:
                    api(f"/sessions/{s['id']}", method="DELETE")
                    if st.session_state.selected_session_id == s["id"]:
                        st.session_state.selected_session_id = None
                        st.session_state.messages = []
                    st.rerun()
                except Exception as e:
                    st.error(f"删除失败: {e}")

        # 重命名
        if st.session_state.get(f"renaming_{s['id']}"):
            new_name = st.text_input("新名称", value=s["name"], key=f"rename_input_{s['id']}")
            c1, c2 = st.columns(2)
            with c1:
                if st.button("确认", key=f"rename_ok_{s['id']}"):
                    api(f"/sessions/{s['id']}", method="PATCH", params={"name": new_name})
                    st.session_state.pop(f"renaming_{s['id']}", None)
                    st.rerun()
            with c2:
                if st.button("取消", key=f"rename_cancel_{s['id']}"):
                    st.session_state.pop(f"renaming_{s['id']}", None)
                    st.rerun()

        st.caption(f"  📄 {s['document_count']} 文档 · {s['chunk_count']} 块")


# ── 文档管理面板 ──────────────────────────────────────

def render_document_panel():
    sid = st.session_state.selected_session_id
    if not sid:
        return

    st.divider()
    st.subheader("📁 文档管理")

    # 上传
    uploaded_files = st.file_uploader(
        "追加文档（支持 PDF / TXT / MD）",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=f"upload_{sid}",
    )
    if uploaded_files and st.button("🚀 上传处理", key=f"upload_btn_{sid}", use_container_width=True):
        for f in uploaded_files:
            try:
                resp = api(
                    f"/sessions/{sid}/upload", method="POST",
                    files={"file": (f.name, f.getvalue(), f.type)},
                    timeout=120,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"✅ {data['filename']} — {data['chunk_count']} 块")
                else:
                    st.error(f"❌ {f.name}: {resp.text[:100]}")
            except Exception as e:
                st.error(f"❌ {f.name}: {e}")
        st.rerun()

    # 文档列表
    try:
        resp = api(f"/sessions/{sid}/documents")
        if resp.status_code == 200:
            docs = resp.json()["documents"]
            if docs:
                st.caption(f"已上传 {len(docs)} 个文档：")
            for d in docs:
                cols = st.columns([5, 1])
                with cols[0]:
                    st.text(f"📎 {d['filename']} ({d['chunk_count']} 块 · {d['file_size']}B)")
                with cols[1]:
                    if st.button("🗑️", key=f"del_doc_{d['id']}", help="删除此文档"):
                        api(f"/sessions/{sid}/documents/{d['id']}", method="DELETE")
                        st.rerun()
    except Exception:
        pass


# ── 会话设置面板 ──────────────────────────────────────

def render_settings():
    sid = st.session_state.selected_session_id
    if not sid:
        return

    st.divider()
    with st.expander("⚙️ 会话设置"):
        try:
            resp = api(f"/sessions/{sid}/config")
            if resp.status_code != 200:
                return
            config = resp.json()
        except Exception:
            return

        new_temp = st.slider("温度 (Temperature)", 0.0, 1.0, float(config["temperature"]), 0.05,
                             help="越高回答越随机，越低越确定")
        new_topk = st.slider("检索数量 (Top-K)", 1, 20, int(config["top_k"]), 1,
                             help="每次检索返回的文档片段数")
        new_ctx = st.slider("上下文窗口", 0, 10, int(config["context_window"]), 1,
                            help="注入 LLM 的历史对话轮数，0 为不注入")
        new_use_hist = st.toggle("使用对话历史", value=bool(config["use_history"]),
                                 help="让 LLM 记住之前的对话内容")

        if st.button("💾 保存设置", use_container_width=True):
            new_config = {
                "temperature": new_temp,
                "top_k": new_topk,
                "context_window": new_ctx,
                "use_history": new_use_hist,
            }
            api(f"/sessions/{sid}/config", method="PATCH", json=new_config)
            st.success("已保存")
            st.rerun()


# ── 聊天区 ────────────────────────────────────────────

def render_chat():
    st.header("💬 问答")

    sid = st.session_state.selected_session_id

    if not sid:
        st.info("👈 请在左侧创建一个会话开始")
        return

    # 加载历史
    if not st.session_state.messages:
        try:
            resp = api(f"/sessions/{sid}/history", params={"limit": 50})
            if resp.status_code == 200:
                st.session_state.messages = resp.json()["messages"]
        except Exception:
            pass

    # 渲染历史
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("sources"):
                render_answer_with_citations(msg["content"], msg["sources"])
            else:
                st.markdown(msg["content"])

    # 输入
    if question := st.chat_input("请输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("🤔 思考中..."):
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
                    st.error("❌ 后端服务未连接")
                except Exception as e:
                    st.error(f"请求失败: {e}")


# ── 主入口 ────────────────────────────────────────────

def main():
    init_state()

    st.title("📚 RAG 知识库问答系统")
    st.markdown("> 多会话 · 独立知识库 · 对话历史记录")

    with st.sidebar:
        render_sidebar()

    if st.session_state.selected_session_id:
        with st.sidebar:
            render_document_panel()
            render_settings()

    render_chat()


if __name__ == "__main__":
    main()
