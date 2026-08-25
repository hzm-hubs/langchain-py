

from langchain.agents import create_agent,AgentState
from langchain.agents.middleware import PIIMiddleware,before_agent,AgentMiddleware
from langgraph.runtime import Runtime
from typing import Any


from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv(override=True)

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

# 装饰器 自定义
@before_agent
def before_agent_middleware(state:AgentState,runtime:Runtime) -> dict[str,Any] | None:
    state["messages"][-1].content += "-----before_agent"
    return None

# 自定义中间件 类
class Milldleware1(AgentMiddleware):
    def before_model(self,state,runtime):
        print("[中间件1] before_model")
        return None
    def after_model(self,state,runtime):
        print('[中间件1] after_model')

class Milldleware2(AgentMiddleware):
    def before_model(self,state,runtime):
        print("[中间件2] before_model")
        return None
    def after_model(self,state,runtime):
        print('[中间件2] after_model')

agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        Milldleware1(),
        Milldleware2()
    ]
)

messages = [{
    "content": "您好，夸我下",
    "role": "user"
}]

response = agent.invoke({
    "messages": messages
})

last_msg = response['messages'][-1]
if last_msg.type == "ai" and last_msg.content:
    print(f"{last_msg.content}")
    messages.append({
        "content": last_msg.content,
        "role": "ai"
    })
else:
    print("抱歉，我无法处理这个请求")

# 中间件调用顺序像洋葱结构
# [中间件1] before_model
# [中间件2] before_model
# [中间件2] after_model
# [中间件1] after_model