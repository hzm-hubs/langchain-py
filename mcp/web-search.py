import asyncio
import os
from pathlib import Path

from dotenv import load_dotenv
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio
import mcp.types as types
from tavily import TavilyClient

# 显式定位项目 .env，客户端从其他工作目录启动本文件也能加载配置。
load_dotenv(Path(__file__).resolve().parents[1] / ".env")

# 创建MCP服务器实例
server = Server("web-search-server")

@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """暴露搜索工具给MCP客户端"""
    return [
        types.Tool(
            name="web_search",
            description="在互联网上实时搜索最新信息",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1, "description": "搜索关键词"},
                    "max_results": {"type": "integer", "minimum": 1, "maximum": 20, "default": 3}
                },
                "required": ["query"]
            }
        )
    ]

@server.call_tool()
async def handle_call_tool(
    name: str, 
    arguments: dict | None
) -> list[types.TextContent]:
    """执行搜索并返回结果"""
    if name != "web_search":
        raise ValueError(f"未知工具: {name}")
    
    arguments = arguments or {}
    query = arguments.get("query")
    max_results = arguments.get("max_results", 3)
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query 必须是非空字符串")
    if type(max_results) is not int or not 1 <= max_results <= 20:
        raise ValueError("max_results 必须是 1 到 20 的整数")
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("请在项目 .env 或环境变量中设置 TAVILY_API_KEY")
    
    # 调用Tavily API进行实时搜索
    # 同步网络请求放到工作线程，避免阻塞 MCP 的异步事件循环。
    tavily = TavilyClient(api_key=api_key)
    response = await asyncio.to_thread(
        tavily.search, query=query.strip(), max_results=max_results, timeout=30
    )
    
    # 格式化返回结果
    results = []
    for result in response.get("results", []):
        results.append(f"标题: {result['title']}\n内容: {result['content']}\n链接: {result['url']}\n")
    
    return [types.TextContent(
        type="text",
        text="\n".join(results) if results else "未找到相关信息"
    )]

async def main():
    """启动MCP服务器（通过stdio通信）"""
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="web-search-server",
                server_version="1.0.0",
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )

if __name__ == "__main__":
    asyncio.run(main())
