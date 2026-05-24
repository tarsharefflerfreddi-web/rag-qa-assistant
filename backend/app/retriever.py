"""RAG 知识库问答系统 - 检索问答链（支持多轮对话）"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from app.config import LLM_API_KEY, LLM_API_BASE, LLM_MODEL, LLM_TEMPERATURE
from app.models import SessionConfig
from app.vector_store import similarity_search

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """你是一个专业的 RAG 知识库问答助手。请基于提供的参考文档内容回答用户问题。

规则：
1. 仅基于提供的参考文档内容回答，不要编造信息
2. 如果参考文档内容不足以回答，请明确说明"文档中没有相关信息"
3. 引用参考文档时，在句末加上 [1]、[2] 等编号标记
4. 回答简洁、准确、有条理

{chat_history}
参考文档内容：
{context}""",
    ),
    ("human", "{question}"),
])


def format_context(retrieval_results: list[tuple[str, float, str]]) -> str:
    parts = []
    for i, (content, score, source) in enumerate(retrieval_results, 1):
        parts.append(f"[{i}] 文件: {source} (相关性: {score:.3f})\n{content}\n")
    return "\n---\n".join(parts)


def format_chat_history(messages: list[dict]) -> str:
    """将最近的消息转换为对话历史上下文"""
    if not messages:
        return ""
    lines = ["\n最近的对话历史："]
    for m in messages:
        role_label = "用户" if m["role"] == "user" else "助手"
        lines.append(f"{role_label}: {m['content']}")
    lines.append("")
    return "\n".join(lines)


def query(
    collection_name: str,
    question: str,
    config: SessionConfig | None = None,
    chat_history: list[dict] | None = None,
) -> tuple[str, list[dict]]:
    if config is None:
        config = SessionConfig()

    results = similarity_search(collection_name, question, k=config.top_k)
    if not results:
        return "知识库为空，请先上传文档。", []

    context = format_context(results)

    history_text = ""
    if config.use_history and chat_history:
        recent = chat_history[-config.context_window * 2:]
        history_text = format_chat_history(recent)

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=config.temperature,
        api_key=LLM_API_KEY,
        base_url=LLM_API_BASE,
    )

    chain = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough(), "chat_history": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke({
        "context": context,
        "question": question,
        "chat_history": history_text,
    })

    sources = [
        {"content": content[:200], "score": round(score, 3), "source": source}
        for content, score, source in results
    ]
    return answer, sources
