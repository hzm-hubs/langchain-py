from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv(override=True)


model = ChatDeepSeek(
    model="deepseek-v4-flash",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

messages = [{
    "content": "你好",
    "role": "user"
}]

# 直接输出
res = model.invoke(messages)
print(res)

# 流式
# for chunk in model.stream(messages):
#     print(chunk.text, end="")