# MCP 网络搜索示例

`web-search.py` 是 stdio MCP 服务端，提供 `web_search` 工具，由 Tavily 执行网络搜索。
`use-search.py` 是客户端，会自动启动并关闭服务端子进程，不需要先手动启动服务。

## 安装

建议使用独立虚拟环境，避免影响其他示例的依赖。在项目根目录执行：

```bash
python3 -m venv .venv-mcp
source .venv-mcp/bin/activate
python -m pip install -r mcp/requirements.txt
python -m pip check
```

项目根目录 `.env` 配置：

```dotenv
TAVILY_API_KEY=你的Tavily密钥
# 仅 --agent 模式需要下面三个配置
DEEPSEEK_API_KEY=你的DeepSeek密钥
DEEPSEEK_BASE_URL=你的DeepSeek服务地址
DEEPSEEK_MODEL=deepseek-v4-flash
```

环境变量优先于 `.env`。模型名称应填写你的服务实际支持的名称。

## 调用

直接通过 MCP 搜索，不调用大语言模型：

```bash
python mcp/use-search.py "LangChain MCP 官方文档" --max-results 3
```

由 DeepSeek Agent 选择搜索参数并根据结果生成回答：

```bash
python mcp/use-search.py "搜索 LangChain MCP 的接入方法，附上来源" --agent
```

直接模式也可只安装 `mcp>=1.28,<2`、`tavily-python` 和 `python-dotenv`。
服务端使用 stdio，不监听 HTTP 端口。单独运行 `python mcp/web-search.py`
会等待 MCP 协议消息，不会显示聊天输入框；不要向服务端 stdout 添加普通打印。

`web-search.json` 是另一个通过 npx 启动第三方服务的配置，不参与这两个 Python 文件的运行。
