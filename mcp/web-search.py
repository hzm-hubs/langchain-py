import asyncio
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio
import mcp.types as types
from tavily import TavilyClient

# 初始化Tavily客户端（记得设置环境变量 TAVILY_API_KEY）
tavily = TavilyClient()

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
                    "query": {"type": "string", "description": "搜索关键词"},
                    "max_results": {"type": "number", "default": 3}
                },
                "required": ["query"]
            }
        )
    ]

@server.call_tool()
async def handle_call_tool(
    name: str, 
    arguments: dict
) -> list[types.TextContent]:
    """执行搜索并返回结果"""
    if name != "web_search":
        raise ValueError(f"未知工具: {name}")
    
    query = arguments.get("query")
    max_results = arguments.get("max_results", 3)
    
    # 调用Tavily API进行实时搜索
    response = tavily.search(query=query, max_results=max_results)
    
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
                server_version="1.0.0"
            ),
        )

if __name__ == "__main__":
    asyncio.run(main())