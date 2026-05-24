"""RAG 知识库问答系统 - 检索问答链"""

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

from app.config import LLM_API_KEY, LLM_API_BASE, LLM_MODEL, LLM_TEMPERATURE
from app.vector_store import similarity_search


# 提示模板
RAG_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        """你是一个专业的 RAG 知识库问答助手。请基于提供的参考文档内容回答用户问题。

规则：
1. 仅基于提供的参考文档内容回答，不要编造信息
2. 如果参考文档内容不足以回答，请明确说明"文档中没有相关信息"
3. 引用参考文档时，在句末加上 [1]、[2] 等编号标记（对应参考文档的编号）
4. 回答尽可能简洁、准确、有条理

参考文档内容：
{context}""",
    ),
    ("human", "{question}"),
])


def format_context(retrieval_results: list[tuple[str, float, str]]) -> str:
    """将检索结果格式化为上下文文本"""
    parts = []
    for i, (content, score, source) in enumerate(retrieval_results, 1):
        parts.append(f"[来源 {i}] 文件: {source} (相关性: {score:.3f})\n{content}\n")
    return "\n---\n".join(parts)


def query(question: str, top_k: int = 4) -> tuple[str, list[dict]]:
    """
    执行 RAG 问答

    Args:
        question: 用户问题
        top_k: 检索文档数

    Returns:
        (答案, 来源列表)
    """
    # 1. 向量检索
    results = similarity_search(question, k=top_k)
    if not results:
        return "知识库为空，请先上传文档。", []

    # 2. 格式化上下文
    context = format_context(results)

    # 3. 调用 LLM 生成回答
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=LLM_API_KEY,
        base_url=LLM_API_BASE,
    )

    chain = (
        {"context": RunnablePassthrough(), "question": RunnablePassthrough()}
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )

    answer = chain.invoke({"context": context, "question": question})

    # 4. 整理来源
    sources = [
        {"content": content[:200], "score": round(score, 3), "source": source}
        for content, score, source in results
    ]

    return answer, sources
