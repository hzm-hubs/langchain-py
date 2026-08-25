from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware

load_dotenv(override=True)

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

messages = []

# 该中间件监控消息令牌计数，并在达到阈值时自动汇总旧消息，同时保留最新消息，并通过确保AI/工具消息对保持在一起，来维持上下文的连续性。
agent = create_agent(
    model=model,
    middleware=[
        SummarizationMiddleware(
            model=model,
            trigger=("tokens", 4000),
            keep=("messages", 20),
        ),
    ],
)

agent.invoke({
    "messages": messages
})