import os

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from langchain_core.tools import tool
import math
from datetime import datetime, timedelta

from langchain.agents import create_agent

# 从.env文件中加载环境变量
load_dotenv(override=True)

# 初始化模型
model = init_chat_model(
    model="deepseek-v4-flash",
    model_provider="deepseek",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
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



class SmartAssistant:
    "多功能智能助手"
    def __init__(self):
        # 初始化模型
        self.model = self.model

        # 工具列表
        self.tools = [
            get_weather,
            calculator,
            get_time_info
        ]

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
        self.agent = create_agent(
            model=self.model,
            tools = self.tools,
            system_prompt=system_prompt
        )

        #对话历史
        self.messages = []

    def chat(self,user_input:str) -> str:
        """添加对话信息"""
        self.messages.append({"role": "user","content": user_input})

        """调用 agent"""
        result = self.agent.invoke({"messages":self.messages})

        """更新消息历史"""
        self.messages = result["messages"]

        """返回最后一条AI消息"""
        for msg in reversed(self.messages):
            if msg.type == "ai" and msg.content:
                return msg.content

        return "抱歉，我无法处理这个请求"


    def reset(self):
        """重置对话历史"""
        self.messages = []


### 调用

def main():
    assistant = SmartAssistant()

    print("您好！")

    while True:
        user_input = input("\n 您：")

        if user_input.lower() == 'quit':
            print("再见！")
            break

        if user_input.lower() == 'reset':
            assistant.reset()

        if not user_input.strip():
            continue

        # 调用
        response = assistant.chat(user_input)
        print(f"助手：{response}")


if __name__ == "__main__":
    main()