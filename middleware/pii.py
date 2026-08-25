from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv(override=True)

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

# PIIMiddleware 中间件能够检测常见的个人身份信息（PII）类型，并采用可配置的策略来处理这些信息。它能够检测用户输入和代理输出中的电子邮件、信用卡、IP地址、MAC地址和网址。
agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        PIIMiddleware("email",strategy="redact",apply_to_input=True),
        PIIMiddleware("credit_card",strategy="mask",apply_to_input=True),
        PIIMiddleware("url",strategy="hash",apply_to_input=True),
        PIIMiddleware("ip",strategy="block",apply_to_input=True),
    ]
)