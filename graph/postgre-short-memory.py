#  短期记忆
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_core.runnables import Runnable
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv
from dataclasses import dataclass
import os

# 从.env文件中加载环境变量
load_dotenv(override=True)

model = init_chat_model(
    model="deepseek-v4-flash",
    model_provider="deepseek",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

# 以 postgres 借助数据库实现长期记忆
# 请将连接字符串中的 user, password, host, port, dbname 替换为你自己的信息
# DB_URI = "postgresql://langgraph_user:1233@localhost:5432/langgraph_db?sslmode=disable"
DB_URL = f"postgresql://{os.getenv('POSTGRESQL_USERNAME')}:{os.getenv('POSTGRESQL_PASSWORD')}@{os.getenv('POSTGRESQL_URL')}/postdb?sslmode=disable"

print('开始连接数据库')

with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    # 初始化
    # 首次运行时必须执行 setup()，它会自动在数据库中创建必要的表
    # setup() 是幂等的，多次执行不会有副作用
    checkpointer.setup()

    agent = create_agent(
        model=model,
        tools=[],
        checkpointer=checkpointer
    )

    config = {
        "configurable": {
            "thread_id": '1'
        }
    }

    print('第一轮对话')

    response1 = agent.invoke({
        "messages": [{"role": "user", "content": "你好，我是张三"}]   
    },
    config
    )

    for msg in response1["messages"]:
        msg.pretty_print()

    response2 = agent.invoke({
        "messages": [{"role": "user", "content": "你好，我是谁"}]   
    },
    config
    )

    for msg in response2["messages"]:
        msg.pretty_print()


