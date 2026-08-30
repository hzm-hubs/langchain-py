#  短期记忆
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from dotenv import load_dotenv
import os
from utils.common import outputInvokeContent

# 从.env文件中加载环境变量
load_dotenv(override=True)


model = init_chat_model(
    model="deepseek-v4-flash",
    model_provider="deepseek",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)


checkPointer = InMemorySaver() #声明一个内存级存储实例用于村粗消息数据

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=checkPointer
)

config = {
    "configurable": {
        "thread_id": "1" # 使用相同的id可以把消息队列收集到一块内存实例
    }
}

print('第一轮对话')

response1 = agent.invoke({
    "messages": [{"role": "user", "content": "你好，我是张三"}]   
},
config=config
)

print(outputInvokeContent(response1))

print('第二轮对话')

response2 = agent.invoke({
    "messages": [{"role": "user", "content": "我叫什么？"}]
},
config=config) # 借助相同的 thread_id 第二次可以使用第一次输入的内容回答，有点类似于使用while的多伦对话

print(outputInvokeContent(response2))

# 下方执行命令可以将执行的根目录移动到外层，以支持引入 outputInvokeContent 成功
# python3 -m graph.short_term_memory.py