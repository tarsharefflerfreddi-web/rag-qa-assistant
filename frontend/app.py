"""RAG 知识库问答系统 - Streamlit 前端"""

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

CSS = """
<style>
.source-badge {
    display: inline-block;
    width: 20px; height: 20px;
    line-height: 20px; text-align: center;
    border-radius: 50%;
    background: #e8f0fe; color: #1a73e8;
    font-size: 12px; font-weight: bold;
    cursor: pointer;
    margin: 0 2px;
    text-decoration: none;
}
.source-badge:hover { background: #d2e3fc; }
.source-detail { display: none; }
.source-detail:target { display: block; }
</style>
"""

def render_answer_with_citations(answer, sources):
    """将 [1][2] 替换为可点击徽章，并在下方显示来源详情"""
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

    html = "".join(html_parts)
    st.html(f'<div style="line-height:1.8">{html}</div>')

    if sources:
        st.divider()
        st.caption("📎 参考来源")
        for i, s in enumerate(sources, 1):
            st.html(
                f'<div id="source-{i}" style="margin-bottom:12px;padding:8px;'
                f'border-left:3px solid #1a73e8;background:#f8f9fa;border-radius:4px">'
                f'<b>[{i}]</b> 📄 {s["source"]} '
                f'<span style="color:#888">(相关度: {s["score"]})</span><br>'
                f'<span style="color:#555;font-size:0.9em">{s["content"]}</span>'
                f'</div>'
            )


def main():
    st.title("📚 RAG 知识库问答系统")
    st.markdown("> 上传文档 → 自动处理 → 基于 LLM 智能问答")

    with st.sidebar:
        st.header("📄 文档管理")

        try:
            resp = requests.get(f"{API_BASE}/status", timeout=30)
            if resp.status_code == 200:
                status = resp.json()
                st.info(f"📊 知识库状态: {status['chunk_count']} 个文档块")
        except requests.exceptions.ConnectionError:
            st.error("❌ 后端服务未连接，请确保 API 已启动")
            return

        st.divider()

        uploaded_files = st.file_uploader(
            "选择文档上传",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
        )

        if uploaded_files:
            if st.button("🚀 上传并处理", use_container_width=True):
                process_upload(uploaded_files)

        st.divider()

        if st.button("🗑️ 清空知识库", use_container_width=True, type="secondary"):
            try:
                resp = requests.post(f"{API_BASE}/clear", timeout=10)
                if resp.status_code == 200:
                    st.success("知识库已清空")
                    st.rerun()
            except Exception as e:
                st.error(f"清空失败: {e}")

    st.header("💬 问答")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant" and msg.get("sources"):
                render_answer_with_citations(msg["content"], msg["sources"])
            else:
                st.markdown(msg["content"])

    if question := st.chat_input("请输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("🤔 思考中..."):
                try:
                    resp = requests.post(
                        f"{API_BASE}/query",
                        json={"question": question, "top_k": 4},
                        timeout=60,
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


def process_upload(uploaded_files):
    progress_bar = st.progress(0, text="准备上传...")
    total = len(uploaded_files)
    success = 0
    errors = []

    for i, file in enumerate(uploaded_files):
        try:
            files = {"file": (file.name, file.getvalue(), file.type)}
            resp = requests.post(f"{API_BASE}/upload", files=files, timeout=120)
            if resp.status_code == 200:
                result = resp.json()
                success += 1
                st.success(f"✅ {result['filename']} - {result['chunk_count']} 个文档块")
            else:
                errors.append(f"{file.name}: {resp.json().get('detail', '未知错误')}")
        except Exception as e:
            errors.append(f"{file.name}: {str(e)}")
        progress_bar.progress((i + 1) / total, text=f"处理中 ({i+1}/{total})")

    if errors:
        with st.expander(f"❌ {len(errors)} 个文件处理失败"):
            for err in errors:
                st.error(err)

    if success == total:
        st.success(f"🎉 全部 {total} 个文件处理完成！")


if __name__ == "__main__":
    main()
