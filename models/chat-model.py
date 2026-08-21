from langchain.chat_models import init_chat_model
from dotenv import load_dotenv
import os

load_dotenv(override=True)

model = init_chat_model(
    model="deepseek:deepseek-v4-flash",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

messages = [{
    "content": "你好，今天星期几",
    "role": "user"
}]

res = model.invoke(messages)

messages.append({
    "content": res.content,
    "role": "AI"
})

print(messages)

# for chunk in model.stream(messages):
#     print(chunk.text, end="")