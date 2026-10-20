"""将文档切分、向量化并上传到远程 PostgreSQL/pgvector。

安装依赖（请在项目虚拟环境中执行）：
    python -m pip install -U langchain-core langchain-text-splitters \
        langchain-postgres "psycopg[binary,pool]" sentence-transformers python-dotenv

数据库管理员还需执行一次：
    CREATE EXTENSION IF NOT EXISTS vector;
"""

import asyncio
import hashlib
import os
from typing import Iterable
from urllib.parse import quote_plus
from uuid import NAMESPACE_URL, uuid5

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGEngine, PGVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import SentenceTransformer
from sqlalchemy import create_engine, inspect, text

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


def find_new_documents(connection, table_name: str, documents: list[Document]):
    """按片段正文去重，兼容之前使用其他 ID 上传的记录。

    同一正文只保留首次出现的来源元数据；不会删除或覆盖已有文档。
    表名由 SQLAlchemy 方言引用，正文使用绑定参数。
    """
    unique = {}
    empty_count = 0
    for document in documents:
        if not document.page_content.strip():
            empty_count += 1
            continue
        unique.setdefault(document.page_content, document)

    quoted_table = connection.dialect.identifier_preparer.quote_identifier(table_name)
    statement = text(
        f'SELECT content FROM public.{quoted_table} WHERE content = ANY(:contents)'
    )
    candidates = list(unique)
    pending = []
    # 分批查询，不加载整个远程知识库，也不会重新计算已入库片段的向量。
    for start in range(0, len(candidates), 100):
        batch = candidates[start:start + 100]
        existing = set(connection.execute(statement, {"contents": batch}).scalars())
        pending.extend(unique[content] for content in batch if content not in existing)

    ids = [
        str(uuid5(NAMESPACE_URL, "rag-content:" + hashlib.sha256(
            document.page_content.encode("utf-8")
        ).hexdigest()))
        for document in pending
    ]
    return pending, ids, len(documents) - len(pending) - empty_count, empty_count


def main() -> None:
    load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

    table_name = os.getenv("PGVECTOR_TABLE", "rag_demo_documents")
    if not table_name.strip():
        raise ValueError("PGVECTOR_TABLE 不能为空，请填写不含 schema 前缀的表名")
    documents = build_documents()
    if not documents:
        print("没有可上传的文档片段，已跳过入库。")
        return

    url = build_connection_url()
    database = create_engine(url)
    engine = None
    try:
        # has_table 只查询数据库元数据；已有表时不再执行 CREATE EXTENSION/CREATE TABLE。
        with database.connect() as connection:
            table_exists = inspect(connection).has_table(table_name, schema="public")
            if table_exists:
                print(f"复用已有向量表：public.{table_name}")
                pending, document_ids, skipped, empty_count = find_new_documents(
                    connection, table_name, documents
                )
            else:
                pending, document_ids, skipped, empty_count = None, None, 0, 0

        if table_exists and not pending:
            print(f"没有新增内容：跳过重复片段 {skipped} 个、空白片段 {empty_count} 个。")
            return

        embedding_model = SentenceTransformerEmbeddings(
            os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
        )
        engine = PGEngine.from_connection_string(url=url)
        if not table_exists:
            engine.init_vectorstore_table(
                table_name=table_name,
                vector_size=embedding_model.dimension,
            )
            print(f"已创建向量表：public.{table_name}")
            with database.connect() as connection:
                pending, document_ids, skipped, empty_count = find_new_documents(
                    connection, table_name, documents
                )

        vector_store = PGVectorStore.create_sync(
            engine=engine,
            table_name=table_name,
            embedding_service=embedding_model,
        )
        # 稳定 UUID 兼容默认 ID 列；分批上传后，重跑可以跳过已成功的批次。
        for start in range(0, len(pending), 64):
            vector_store.add_documents(
                documents=pending[start:start + 64],
                ids=document_ids[start:start + 64],
            )
            print(f"上传进度：{min(start + 64, len(pending))}/{len(pending)}")
        print(f"已上传 {len(pending)} 个新增片段，跳过重复 {skipped} 个、空白 {empty_count} 个。")
        print_uploaded_documents(pending)

        query = "LangGraph 适合解决什么问题？"
        results = vector_store.similarity_search(query, k=2)
        print(f"\n检索测试：{query}")
        print_uploaded_documents(results)
    finally:
        try:
            if engine is not None:
                asyncio.run(engine.close())
        finally:
            database.dispose()


if __name__ == "__main__":
    main()
