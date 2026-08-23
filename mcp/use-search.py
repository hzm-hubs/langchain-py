import asyncio
from langchain.agents import create_react_agent, AgentExecutor
from langchain_openai import ChatOpenAI
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_core.prompts import PromptTemplate

async def main():
    # 1. 连接到刚才启动的MCP服务器（通过子进程方式，也可以通过在线链接）
    client = MultiServerMCPClient({
        "search": {
            "command": "python",  # 启动服务端的命令
            "args": ["mcp_search_server.py"],
            "transport": "stdio"
        }
    })
    
    # 2. 获取MCP提供的工具列表
    tools = await client.get_tools()
    
    # 3. 创建LLM（这里用OpenAI，你也可以换本地模型）
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)
    
    # 4. 创建Agent（使用ReAct模板）
    prompt = PromptTemplate.from_template(
        """你是一个有帮助的助手，可以搜索互联网获取实时信息。
        
        可用工具: {tools}
        
        工具名称: {tool_names}
        
        {agent_scratchpad}
        
        问题: {input}
        """
    )
    agent = create_react_agent(llm, tools, prompt)
    executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    # 5. 执行查询
    result = await executor.ainvoke({
        "input": "2026年最热门的人工智能趋势是什么？请搜索最新信息"
    })
    print("\n最终回答:", result["output"])

if __name__ == "__main__":
    asyncio.run(main())