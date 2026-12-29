import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate


def main():
    load_dotenv()

    persist_dir = Path(__file__).parent / "chroma_db"

    dashscope_key = os.getenv("DASHSCOPE_API_KEY")
    embedding_model = os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding")

    oneapi_base = os.getenv("ONEAPI_BASE_URL", "http://localhost:3000/v1")
    oneapi_key = os.getenv("ONEAPI_API_KEY")
    chat_model = os.getenv("CHAT_MODEL", "deepseek-chat")

    if not dashscope_key:
        raise ValueError("缺少 DASHSCOPE_API_KEY")
    if not oneapi_key:
        raise ValueError("缺少 ONEAPI_API_KEY")

    embeddings = DashScopeEmbeddings(
        model=embedding_model,
        dashscope_api_key=dashscope_key,
    )

    vector_store = Chroma(
        persist_directory=str(persist_dir),
        embedding_function=embeddings,
    )

    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    llm = ChatOpenAI(
        base_url=oneapi_base,
        api_key=oneapi_key,
        model=chat_model,
        temperature=0,
    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "你是实训课程资料问答助手。只能根据提供的【参考资料】回答。"
            "如果参考资料中没有答案，请回答：当前资料中未找到依据，请咨询助教。"
            "不要编造资料里没有的信息。回答时请注明参考的文件名。"
        ),
        (
            "human",
            "【参考资料】\n{context}\n\n【用户问题】\n{question}"
        ),
    ])

    chain = prompt | llm

    question = "为什么访问 localhost:8012 打不开？"
    docs = retriever.invoke(question)

    print("检索到的片段：")
    for i, d in enumerate(docs):
        print(f"--- {i + 1} ---")
        print("source:", d.metadata.get("source"))
        print("permission:", d.metadata.get("permission"))
        print(d.page_content[:200])
        print()

    context = "\n\n".join(
        f"[{d.metadata.get('source')}]\n{d.page_content}"
        for d in docs
    )

    response = chain.invoke({
        "context": context,
        "question": question,
    })

    print("回答：")
    print(response.content)


if __name__ == "__main__":
    main()