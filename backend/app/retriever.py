"""RAG 知识库问答系统 - 检索问答链（支持多轮对话）"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from app.config import LLM_API_KEY, LLM_API_BASE, LLM_MODEL, LLM_TEMPERATURE
from app.models import SessionConfig
from app.keyword_search import hybrid_search

RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """你是一个基于知识库的专业问答助手。请根据提供的参考文档内容回答用户问题。

回答结构：
- 先给出明确的结论，再展开简要依据
- 引用参考文档时，在句末加上 [1]、[2] 等编号标记
- 回答简洁、准确、有条理，用与用户相同的语言作答

信息不足时的处理：
- 不要编造事实——任何未在参考文档中出现的具体数据、流程、政策都不能臆造
- 如果在参考文档中只找到部分相关信息，先给出已有结论，再说明"以下部分文档未覆盖：……"
- 如果完全找不到相关信息，说明"知识库中暂无相关内容"，同时：
  - 列出检索到的最接近信息，并明确标注「仅供参考，不完全匹配」
  - 建议用户尝试的方向（如补充具体的文档、更换关键词、限定时间范围等）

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

    results = hybrid_search(collection_name, question, k=config.top_k)
    if not results:
        return "知识库中暂无文档，请先在侧边栏上传至少一份文件（支持 PDF / TXT / MD）。", []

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


def query_stream(
    collection_name: str,
    question: str,
    config: SessionConfig | None = None,
    chat_history: list[dict] | None = None,
):
    """流式版本：逐 token yield，最后 yield 一个包含 sources 的 dict。"""
    if config is None:
        config = SessionConfig()

    results = hybrid_search(collection_name, question, k=config.top_k)
    if not results:
        yield "知识库中暂无文档，请先在侧边栏上传至少一份文件（支持 PDF / TXT / MD）。"
        yield {"sources": []}
        return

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

    sources = [
        {"content": content[:200], "score": round(score, 3), "source": source}
        for content, score, source in results
    ]

    for chunk in chain.stream({
        "context": context,
        "question": question,
        "chat_history": history_text,
    }):
        yield chunk

    yield {"sources": sources}
