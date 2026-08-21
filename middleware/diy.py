import sys,os

# 1. 获取 folder_A 的绝对路径
modelPath = os.path.abspath(os.path.join(os.path.dirname(__file__),'..',"model-init"))

# 2. 将该路径加入 Python 的模块搜索队列中
if modelPath not in sys.path:
    sys.path.append(modelPath)

# 3. 此时可以直接导入 folder_A 里的模块了
from source import model

from langchain.agents import create_agent,AgentState
from langchain.agents.middleware import PIIMiddleware,before_agent
from langgraph.runtime import Runtime
from typing import Any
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
        print("[中间件1] before_model")
        return None
    def after_model(self,state,runtime):
        print('[中间件1] after_model')

agent = create_agent(
    model=model,
    tools=[],
    middleware=[
        Milldleware1(),
        Milldleware2()
    ]
)

# 中间件调用顺序像洋葱结构
# [中间件1] before_model
# [中间件2] before_model
# [中间件2] after_model
# [中间件1] after_model