# 远程 pgvector RAG 问答

`upload_pgvector.py` 负责文档入库，`chat_pgvector.py` 负责检索已有表并生成回答。
问答脚本不会调用建表、安装扩展或删除文档的方法。

## 配置

使用入库时的同一个 Python 环境，并在项目根目录 `.env` 中保留：

```dotenv
POSTGRESQL_USERNAME=数据库用户
POSTGRESQL_PASSWORD=数据库密码
POSTGRESQL_URL=远程主机:5432
PGVECTOR_TABLE=rag_demo_documents
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
DEEPSEEK_API_KEY=模型密钥
DEEPSEEK_BASE_URL=模型服务地址
DEEPSEEK_MODEL=deepseek-flash
```

数据库地址和 Embedding 适配器复用 `upload_pgvector.py`；目前数据库名仍为该文件中的
`postdb`。`EMBEDDING_MODEL` 必须与入库时完全一致，不能仅要求向量维度相同。
`PGVECTOR_TABLE` 必须指向已成功入库的表。保持当前入库使用的表结构和默认列名。

在现有入库依赖之外，需要 `langchain`、`langgraph`、`langchain-deepseek`；
当前脚本不依赖 `langchain_community`。若缺少这些包，在项目虚拟环境中安装：

```bash
python -m pip install "langchain>=1,<2" "langchain-core>=1,<2" langgraph langchain-deepseek
python -m pip check
```

## 运行

从项目根目录运行一次问答：

```bash
python rag/chat_pgvector.py "文档中对这个主题有哪些论述？" --k 4
```

终端连续问答：

```bash
python rag/chat_pgvector.py
```

每轮先将问题向量化，从远程库召回最多 k 个片段，再将片段交给 DeepSeek 回答。
追问时先结合最近聊天记录改写为完整检索问题。终端会显示检索问题、答案、资料来源，
源文档保存了 `page` 元数据时也会显示页码。Word 文件未记录页码时不显示页码。

输入 `clear` 清空当前聊天历史；输入 `quit`、`exit` 或 `再见` 退出。
只保留最近 10 条聊天消息，程序退出后历史不持久化。

这是基础 Top-k RAG：相似度最高不保证内容相关，脚本通过提示词要求资料不足时说明情况，
并未加入相关度阈值或重排序。请先用已入库文档中确有答案的问题验证召回效果。
本机生成查询向量；问题及检索片段会发送给 `.env` 配置的 DeepSeek 模型服务生成回答。
