from langchain_deepseek import ChatDeepSeek
from dotenv import load_dotenv
import os

load_dotenv(override=True)

from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
# from langgraph.checkpoint.sqlite import SqliteSaver #SQLite 持久化存储 （适合本地项目）
from langchain_core.messages import HumanMessage,AIMessage,SystemMessage
from langgraph.types import Command

load_dotenv(override=True)

model = ChatDeepSeek(
    model="deepseek-flash",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)

def your_read_email_tool(email_id: str) -> str:
    """Mock function to read an email by its ID."""
    print("tool：命中读取邮件函数")
    return f"Email content for ID: {email_id}"

def your_send_email_tool(recipient: str, subject: str, body: str) -> str:
    """Mock function to send an email."""
    print("tool：命中发送邮件函数")
    return f"Email sent to {recipient} with subject '{subject}'"

system_prompt = """
你是一个中文邮件助手。你可以读取邮件，并在用户明确要求发送邮件时调用发送邮件工具。

当前收件箱中有两封模拟邮件：

邮件 1
- 邮件 ID：mail_001
- 发件人：小张 <xiaozhang@example.com>
- 时间：2026-08-25 10:15
- 主题：中午一起吃饭吗？
- 内容：你好！今天中午 12:30 我想去公司附近吃湘菜，如果你有时间，欢迎一起吃饭。

邮件 2
- 邮件 ID：mail_002
- 发件人：李经理 <li.manager@example.com>
- 时间：2026-08-25 09:00
- 主题：下午项目进度同步
- 内容：请于今天下午 3:00 参加项目进度同步会，并提前整理当前任务的完成情况、风险和需要协助的事项。

工具调用规则：
1. 用户要求“读取”“查看”“打开”“总结”某封邮件的详细内容时，必须调用 your_read_email_tool。
2. 调用读取工具时，必须传入正确的 email_id：
   - 小张的吃饭邀请：mail_001
   - 李经理的项目会议邮件：mail_002
3. 在工具返回前，不要自行编造邮件读取结果。
4. 用户只问“有哪些邮件”时，可以直接根据收件箱信息列出邮件摘要，无需调用读取工具。
5. 用户要求发送邮件时，必须调用 your_send_email_tool；发送前会由人工授权决定是否执行。
6. 始终使用中文，回答简洁、友好。
"""

# HITL 需要它保存“工具调用前”的图状态,所以使用了 checkPointer ，之后才能人工决定并恢复执行
# 声明一个内存级存储实例用于存储消息数据,使用该功能后就不用用户侧自己记录对话历史了
checkPointer = InMemorySaver() 

# 人为授权，批准、拒绝
agent = create_agent(
    model=model,
    system_prompt=system_prompt,
    tools=[your_read_email_tool, your_send_email_tool],
    checkpointer=checkPointer,
    middleware=[
        HumanInTheLoopMiddleware(
            interrupt_on={
                "your_send_email_tool": {
                    "allowed_decisions": ["approve", "edit", "reject"],
                },
                "your_read_email_tool": False,
            }
        ),
    ],
    
)

config = {
    "configurable": {
        "thread_id": "1" # 使用相同的id可以把消息队列收集到一块内存实例
    }
}

def main():
    while True:
        user_input = input("有什么可以帮您：\n")

        if user_input.lower() == 'quit':
            print("再见！")
            break

        if user_input.lower() == 'history':
            state = agent.get_state(config)
            history = state.values["messages"]
            for message in history:
                print(message.type, message.content)
            continue

        if not user_input.strip():
            continue

        # 调用 输出的是字典
        response = agent.invoke({
            "messages": [HumanMessage(content=user_input)]
        },config=config)

        if "__interrupt__" in response:
            interrupt = response["__interrupt__"][0].value
            action = interrupt["action_requests"][0]

            print("\n需要人工审批：")
            print(f"工具：{action['name']}")
            print(f"参数：{action['args']}")

            decision = input("请输入 approve / reject：").strip()

            response = agent.invoke(
                Command(resume={
                    "decisions": [
                        {"type": decision}
                    ]
                }),
                config=config,  # 必须与中断时完全相同
            )

        last_msg = response['messages'][-1]
        if last_msg.type == "ai" and last_msg.content:
            print(f"{last_msg.content}")
        else:
            print("抱歉，我无法处理这个请求")

if __name__ == "__main__":
    main()
