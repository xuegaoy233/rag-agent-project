import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.embeddings import DashScopeEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma


def infer_permission(file_name: str) -> str:
    """
    根据文件名判断文档权限：
    internal_ 开头 → internal
    其他 → public
    """
    if file_name.startswith("internal_"):
        return "internal"
    return "public"


def load_docs(docs_dir: Path):
    documents = []

    for file_path in sorted(docs_dir.glob("*.txt")):
        content = file_path.read_text(encoding="utf-8")
        permission = infer_permission(file_path.name)

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": file_path.name,
                    "permission": permission,
                },
            )
        )

    return documents


def main():
    load_dotenv()

    docs_dir = Path(__file__).parent / "docs"
    persist_dir = Path(__file__).parent / "chroma_db"

    if not docs_dir.exists():
        raise FileNotFoundError(f"docs 目录不存在: {docs_dir}")

    api_key = os.getenv("DASHSCOPE_API_KEY")
    embedding_model = os.getenv("EMBEDDING_MODEL", "qwen3.7-text-embedding")

    if not api_key:
        raise ValueError("缺少 DASHSCOPE_API_KEY，请在 .env 中配置")

    embeddings = DashScopeEmbeddings(
        model=embedding_model,
        dashscope_api_key=api_key,
    )

    docs = load_docs(docs_dir)
    print(f"读取到文档数: {len(docs)}")

    if not docs:
        raise ValueError("docs 目录下没有 .txt 文档")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=300,
        chunk_overlap=50,
        separators=["\n\n", "\n", "。", "，", " ", ""],
    )

    chunks = splitter.split_documents(docs)
    print(f"切块后数量: {len(chunks)}")

    for i, chunk in enumerate(chunks[:5]):
        print(f"--- 第 {i + 1} 个块 ---")
        print("source:", chunk.metadata.get("source"))
        print("permission:", chunk.metadata.get("permission"))
        print(chunk.page_content[:200])
        print()

    # 每次重建库时先清掉旧库，避免维度或模型变化导致冲突
    if persist_dir.exists():
        import shutil
        shutil.rmtree(persist_dir)
        print(f"已清空旧向量库: {persist_dir}")

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_dir),
    )

    print(f"已写入向量库: {persist_dir}")
    print(f"向量库记录数: {vector_store._collection.count()}")


if __name__ == "__main__":
    main()