#  短期记忆
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.postgres import PostgresSaver
from dotenv import load_dotenv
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
DB_URL="postgressql://langchain……………………"

with PostgresSaver.from_conn_string(DB_URL) as checkpointer:
    # 初始化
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


