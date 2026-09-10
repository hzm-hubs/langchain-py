import os

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

from langgraph.graph import StateGraph, MessagesState, START, END

from langchain_core.messages import SystemMessage, HumanMessage

# 从.env文件中加载环境变量
load_dotenv(override=True)

# 初始化模型
model = init_chat_model(
    model="deepseek-flash",
    model_provider="deepseek",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

SYSTEM_PROMPT = """你是一个友善、专业的AI助手。
### 回答要求
- 使用中文回答
- 以简明扼要的方式回答问题
- 在不确定时主动询问用户
- 不要编造事实
"""

def chat_node(state:MessagesState) -> dict:
    """聊天节点"""
    system = SystemMessage(content=SYSTEM_PROMPT)
    messages = [system] + state["messages"]
    response = model.invoke(messages)
    return {"messages":response}

# 构建图
builder = StateGraph(MessagesState)
builder.add_node("chatbot", chat_node)

builder.add_edge(START, "chatbot")
builder.add_edge("chatbot", END)

graph = builder.compile()

# 多轮对话
def chat(conversation: list,user_input: str) -> list:
    """多轮对话"""
    conversation.append(HumanMessage(content=user_input))
    result = graph.invoke({"messages": conversation})
    conversation = result["messages"]
    last_msg = conversation[-1].content
    return last_msg, conversation

# 多轮示例
history = []
while True:
    user_input = input("请输入您的问题～(输入 'exit' 或 'quit' 或 '再见' 结束对话): \n")
    if user_input.lower() in ["exit", "quit","再见"]:
        print("再见！")
        break
    last_msg, history = chat(history, user_input)
    print(f"助手: {last_msg}\n")



# import time
# for i in range(1, 6):
#     # \r resets the cursor; end="" prevents skipping to a new line
#     print(f"\rCounting: {i}", end="", flush=True)
#     time.sleep(1)