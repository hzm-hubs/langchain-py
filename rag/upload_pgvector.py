"""将文档切分、向量化并上传到远程 PostgreSQL/pgvector。

安装依赖（请在项目虚拟环境中执行）：
    python -m pip install -U langchain-core langchain-text-splitters \
        langchain-postgres "psycopg[binary,pool]" sentence-transformers python-dotenv

数据库管理员还需执行一次：
    CREATE EXTENSION IF NOT EXISTS vector;
"""

import os
from typing import Iterable
from urllib.parse import quote_plus

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer

from pathlib import Path
from load_document import load_local_document


class SentenceTransformerEmbeddings(Embeddings):
    """将 sentence-transformers 模型适配为 LangChain Embeddings 接口。"""

    def __init__(self, model_name: str) -> None:
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=len(texts) > 20,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self._model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    @property
    def dimension(self) -> int:
        """pgvector 表创建时必须指定 embedding 维度。"""
        return self._model.get_sentence_embedding_dimension()


def build_connection_url() -> str:
    """从 .env 组装 psycopg3/SQLAlchemy 连接串，密码中的特殊字符会被转义。"""
    return f"postgresql+psycopg://{os.getenv('POSTGRESQL_USERNAME')}:{os.getenv('POSTGRESQL_PASSWORD')}@{os.getenv('POSTGRESQL_URL')}/postdb"


def build_documents() -> list[Document]:
#     """示例知识库；实际使用时可替换为 PDF、网页或数据库加载的文档。"""
#     source_documents = [
#         Document(
#             page_content="""LangChain 是一个用于构建大语言模型应用的开源框架。
# 它提供模型、提示词、检索、工具与 Agent 等组件，用于组合复杂的 AI 应用。""",
#             metadata={"source": "langchain_intro", "category": "framework"},
#         ),
#         Document(
#             page_content="""RAG（检索增强生成）会先从向量库检索与问题最相关的文档片段，
# 再把这些片段作为上下文交给大语言模型生成回答，从而减少无依据回答。""",
#             metadata={"source": "rag_intro", "category": "rag"},
#         ),
#         Document(
#             page_content="""LangGraph 用于构建具备状态、分支、循环、持久化与人工审批能力的 Agent 工作流。
# 它适合需要多步骤编排的复杂任务。""",
#             metadata={"source": "langgraph_intro", "category": "agent"},
#         ),
#     ]

#     splitter = RecursiveCharacterTextSplitter(chunk_size=120, chunk_overlap=20)

    pdf_path = Path(__file__).resolve().parent.parent.parent.parent/"知识文档"/"毛选"/"毛泽东选集.docx"
    source_documents = load_local_document(str(pdf_path))
    if not source_documents:
        raise ValueError("PDF 未提取到文字，请检查是否为扫描版文件")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
    )
    return splitter.split_documents(source_documents)


def print_uploaded_documents(documents: Iterable[Document]) -> None:
    for index, document in enumerate(documents, start=1):
        print(f"[{index}] {document.metadata} | {document.page_content}")


def main() -> None:
    load_dotenv(override=True)

    embedding_model = SentenceTransformerEmbeddings(
        os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    table_name = os.getenv("PGVECTOR_TABLE", "rag_demo_documents")
    documents = build_documents()
    document_ids = [f"rag-demo-{index}" for index in range(len(documents))]

    # PGEngine/PGVectorStore 来自 langchain-postgres，而不是 langchain_community。
    engine = PGEngine.from_connection_string(url=build_connection_url())
    engine.init_vectorstore_table(
        table_name=table_name,
        vector_size=embedding_model.dimension,
    )
    vector_store = PGVectorStore.create_sync(
        engine=engine,
        table_name=table_name,
        embedding_service=embedding_model,
    )

    # 使重复运行该示例不会反复插入相同的演示文档。
    vector_store.delete(ids=document_ids)
    vector_store.add_documents(documents=documents, ids=document_ids)

    print(f"已上传 {len(documents)} 个文本片段到远程表：{table_name}")
    print_uploaded_documents(documents)

    # 上传后立刻做一次检索，验证远程向量库可读。
    query = "LangGraph 适合解决什么问题？"
    results = vector_store.similarity_search(query, k=2)
    print(f"\n检索测试：{query}")
    print_uploaded_documents(results)


if __name__ == "__main__":
    main()
