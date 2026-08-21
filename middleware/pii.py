import sys,os

# 1. 获取 folder_A 的绝对路径
modelPath = os.path.abspath(os.path.join(os.path.dirname(__file__),'..',"model-init"))

# 2. 将该路径加入 Python 的模块搜索队列中
if modelPath not in sys.path:
    sys.path.append(modelPath)

# 3. 此时可以直接导入 folder_A 里的模块了
from source import model

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware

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