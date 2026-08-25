
import os
from dotenv import load_dotenv

from langchain_deepseek import ChatDeepSeek
from datetime import datetime, timedelta
from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
import math

load_dotenv()

model = ChatDeepSeek(
    model="deepseek-v4-flash",
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)

# 定义工具
@tool
def get_weather(city:str) -> str:
    "获取指定城市的实时天气信息"
    # 先写死数据，后续可以借助 MCP 获取实时信息
    weather_db = {
        "北京": "多云，24-28摄氏度，空气质量良，湿度 45%",
        "上海": "小雨，20-26摄氏度，空气质量良，湿度 50%",
        "广州": "阴天，18-22摄氏度，空气质量良，湿度 55%",
        "深圳": "晴天，30-32摄氏度，空气质量良，湿度 60%",
    }
    result = weather_db.get(city)

    if result:
        return f"{city}:{result}"
    else: 
        return f"抱歉，暂不支持查询{city}的天气信息。"

@tool
def calculator(expression:str) -> str:
    """执行数学计算"""

    try:
        safe_functions = {
            "sqrt": math.sqrt,
            "pow": pow,
            "abs": abs,
            "round": round,
            "sin": math.sin,
            "cos": math.cos,
            "tan": math.tan,
            "log":math.log,
            "pi":math.pi,
            "e":math.e
        }
        result = eval(expression,{"__builtins__":{}},safe_functions)
        return f"{expression}={result}"
    except Exception as e:
        return f"计算出错：{str(e)}\n 提示： 请检查表达式，支持的函数有加减乘除以及三角函数运算"

@tool
def get_time_info(query_type:str = "current") -> str:
    "获取时间相关信息"
    now = datetime.now()

    if query_type == 'current':
        return now.strftime("当前时间：%Y年%m月%d日 %H:%M:%S")
    elif query_type == "date":
        return now.strftime("今天是：%Y年%m月%d日")
    return f"不支持的查询类型：{query_type}"

system_prompt = """你是一个多功能智能助手，可以帮助用户：        
查询天气：使用 get_weather工具
数学计算：使用 calculator 工具
时间查询：使用 get_time_info 工具

重要提示：
1.仔细阅读用户问题，确定需要使用哪个工具
2.如果需要多个工具，按顺序调用
3.用友好、专业的语气回答
4.如果工具返回了数据，要用通俗易懂的语言解释给用户
5.如果无法完成任务，诚实地告诉用户原因

请始终使用中文回答
""" 

tools=[get_time_info,get_weather,calculator]


assistant = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt
)

messages = []

### 调用
def main():
    while True:
        user_input = input("有什么可以帮您：\n")

        if user_input.lower() == 'quit':
            print("再见！")
            break

        if not user_input.strip():
            continue

        messages.append(HumanMessage(content=user_input))

        # 调用 输出的是字典
        # response = assistant.invoke({
        #     "messages": messages
        # })
        # last_msg = response['messages'][-1]
        # if last_msg.type == "ai" and last_msg.content:
        #     print(f"{last_msg.content}")
        #     messages.append(AIMessage(content=last_msg.content))
        # else:
        #     print("抱歉，我无法处理这个请求")

        # 流式
        # ``updates`` 模式返回的是按节点名分组的状态更新，例如
        # {"model": {"messages": [...]}}，并没有顶层 ``messages`` 键。
        # 使用 ``messages`` 模式可以直接得到模型产生的消息分块和元数据。
        response_parts = []
        print("助手：", end="", flush=True)
        for message_chunk, metadata in assistant.stream(
            {"messages": messages},
            stream_mode="messages",
        ):  
            # 每次返回的是一个元组 (AIMessageChunk, metadata)
            # message_chunk 包含 内容、additional_kwargs信息， metadata 返回当前节点、执行位置等信息
            # 工具节点也会产生消息；这里只打印 model 节点最终回复的文本分块。
            if metadata.get("langgraph_node") != "model":
                continue

            content = message_chunk.content
            if isinstance(content, str) and content:
                print(content, end="", flush=True)
                response_parts.append(content)

        # stream 不会修改外部的 messages 列表；保存最终文本以保留下一轮上下文。
        if response_parts:
            messages.append(AIMessage(content="".join(response_parts)))

if __name__ == "__main__":
    main()
