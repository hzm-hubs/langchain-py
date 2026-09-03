import os

from dotenv import load_dotenv

from langchain.chat_models import init_chat_model

from langgraph.graph import StateGraph, MessagesState, START, END

from langchain_core.messages import SystemMessage, HumanMessage

# 从.env文件中加载环境变量
load_dotenv(override=True)

# 初始化模型
model = init_chat_model(
    model="deepseek-v4-flash",
    model_provider="deepseek",
    api_key=os.getenv('DEEPSEEK_API_KEY'),
    base_url=os.getenv('DEEPSEEK_BASE_URL')
)


# 定义专家agent
def research_agent(state:MessagesState) -> dict:
    """研究 Agent: 负责收集信息"""
    system = SystemMessage(content="你是一个专业的研究员，负责收集和整理信息。请简介的总结相关信息。")
    response = model.invoke([system]+state["messages"])
    return {"messages":response}

def writing_agent(state:MessagesState) -> dict:
    """写作 Agent: 负责内容创作"""
    system = SystemMessage(content="你是一个专业的写作者，负责根据已有信息撰写内容。请保持内容清晰流畅")
    response = model.invoke([system]+state["messages"])
    return {"messages":response}

def review_agent(state:MessagesState) -> dict:
    """审校 Agent: 负责治疗控制"""
    system = SystemMessage(content="你是一个专业的编辑，负责审核和改进内容质量。请提出问题并提供建议")
    response = model.invoke([system]+state["messages"])
    return {"messages":response}

# 主管 Agent 决定流程
def supervisor_node(state:MessagesState) -> dict:
    """主管：协调各专家 Agent 的工作"""
    system = SystemMessage(content="""你是一个工作流主管。
    根据任务进度决定下一步应该由哪个 Agent 处理。
    分析对话历史，只返回以下之一：RESEARCH、WRITING、REVIEW、FINISH
    - RESEARCH：需要收集更多信息
    - WRITING：信息充足，可以开始写作
    - REVIEW：写作完成，需要审核
    - FINISH：任务已完成
    """)
    response = model.invoke([system] + state["messages"])
    return {"messages": [response]}

def route_by_supervisor(state:MessagesState) -> dict:
    """根据主管决策路由"""
    last_message = state["messages"][-1].content.strip().upper()

    if 'RESEARCH' in last_message:
        return 'research'
    elif 'WRITING' in last_message:
        return 'writing'
    elif "REVIEW" in last_message:
        return "review"
    else:
        return END

# 构建 agent 图
builder = StateGraph(MessagesState)
builder.add_node('supervisor',supervisor_node)
builder.add_node('research',research_agent)
builder.add_node('writing',writing_agent)
builder.add_node('review',review_agent)

builder.add_edge(START,'supervisor')
builder.add_conditional_edges('supervisor',route_by_supervisor)

# 每个专家完成后返回主管
for agent in ['research','writing','review']:
    builder.add_edge(agent,'supervisor')

graph = builder.compile()
    
# 测试多 Agent 协作
print ("=== 开始多 Agent 协作 ===")
result = graph.invoke({
    "messages": [HumanMessage(content="请帮我写一篇关于 北京 的简短介绍文章")]
})

print("=== 多 Agent 协作完成 ===")
for i, msg in enumerate(result["messages"]):
    print(f"\n[{i+1}] {msg.type}: {msg.content[:300]}...")