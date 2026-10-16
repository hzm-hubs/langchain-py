"""通过 stdio 调用本地 MCP 搜索服务；--agent 启用 DeepSeek 总结。"""

import argparse
import asyncio
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


SERVER_PATH = Path(__file__).resolve().with_name("web-search.py")

async def search_direct(query: str, max_results: int) -> None:
    """先验证 MCP 协议与搜索，不需要调用大语言模型。"""
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(SERVER_PATH)],
        env=dict(os.environ),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            available = await session.list_tools()
            print("MCP 工具：", ", ".join(tool.name for tool in available.tools))
            result = await session.call_tool(
                "web_search", {"query": query, "max_results": max_results}
            )
            for block in result.content:
                if block.type == "text":
                    print(block.text)
            if result.isError:
                raise RuntimeError("MCP 搜索失败，请查看上面的工具错误信息")


async def search_with_agent(query: str, max_results: int) -> None:
    # 可选依赖；直接搜索模式无需安装 LangChain。
    from langchain.agents import create_agent
    from langchain_deepseek import ChatDeepSeek
    from langchain_mcp_adapters.client import MultiServerMCPClient

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise ValueError("请设置 DEEPSEEK_API_KEY")
    client = MultiServerMCPClient({
        "search": {
            "command": sys.executable,
            "args": [str(SERVER_PATH)],
            "transport": "stdio",
            "env": dict(os.environ),
        }
    })
    tools = await client.get_tools()
    model = ChatDeepSeek(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash"),
        api_key=os.environ["DEEPSEEK_API_KEY"],
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
    )
    agent = create_agent(
        model=model,
        tools=tools,
        system_prompt=(
            "你是中文网络搜索助手。回答用户问题前必须调用 web_search 搜索，"
            f"每次最多返回 {max_results} 条结果。根据搜索结果回答，并附上来源链接。"
            "搜索失败时如实说明，不要编造搜索结果。"
        ),
    )
    result = await agent.ainvoke({"messages": [("user", query)]})
    print(result["messages"][-1].content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="LangChain MCP 工具调用官方文档")
    parser.add_argument("--max-results", type=int, choices=range(1, 21), default=3)
    parser.add_argument("--agent", action="store_true", help="使用 DeepSeek Agent 调用 MCP 搜索")
    args = parser.parse_args()
    load_dotenv(SERVER_PATH.parents[1] / ".env")
    if not os.getenv("TAVILY_API_KEY"):
        parser.error("请在项目 .env 或环境变量中设置 TAVILY_API_KEY")
    search = search_with_agent if args.agent else search_direct
    asyncio.run(search(args.query, args.max_results))


if __name__ == "__main__":
    main()


# 运行示例
# 直接测试网络搜索：
# python mcp/use-search.py "LangChain MCP 官方文档" --max-results 3
# 让 DeepSeek 搜索并总结
# python mcp/use-search.py "搜索 LangChain MCP 接入方法，附上来源" --agent