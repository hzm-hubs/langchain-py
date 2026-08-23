from langchain_deepseek import ChatDeepSeek
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import os

load_dotenv(override=True)

class ModelSelf:
    def __init__(self, model="deepseek-v4-flash", keyName='DEEPSEEK_API_KEY', baseName='DEEPSEEK_BASE_URL'):
        self.model = ChatDeepSeek(
            model=model,
            api_key=os.getenv(keyName),
            base_url=os.getenv(baseName)
        )
        self.messages = []

    def chat(self, user_input: str, **kwargs) -> str:
        """
        发送消息并获取回复

        Args:
            user_input: 用户输入
            **kwargs: 用于格式化提示词模板的额外参数

        Returns:
            模型回复内容
        """
        self.messages.append(HumanMessage(content=user_input))
        response = self.model.invoke(self.messages, **kwargs)
        # print(f"助手: {response.content}")
        print(f"{response.content}")
        self.messages.append(AIMessage(content=response.content))
        return response.content if response.content else "抱歉，我无法处理这个请求"

    def stream(self, user_input: str, **kwargs) -> str:
        self.messages.append(HumanMessage(content=user_input))
        response = ''
        for chunk in self.model.stream(self.messages):
            if (chunk.content):
                print(chunk.content, end="")
                response += chunk.content
        self.messages.append(AIMessage(content=response))

    def reset(self):
        self.messages = []

    def getHistory(self) -> list:
        return self.messages
