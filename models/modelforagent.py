import os
from typing import Any, Sequence

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_deepseek import ChatDeepSeek
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatResult
from langchain_core.tools import BaseTool, tool

load_dotenv()

# 自定义封装的类如果要与 create_agent 对接， 必须继承 BaseChatModel 并把工具绑定转发到底层模型
class AgentSelf(BaseChatModel):
    """在原生 ChatDeepSeek 上增加自己的模型封装逻辑。"""

    inner: ChatDeepSeek

    @property
    def _llm_type(self) -> str:
        return "my_deepseek_wrapper"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # 这里可以加入自己的日志、限流、指标记录等逻辑
        return self.inner._generate(
            messages,
            stop=stop,
            run_manager=run_manager,
            **kwargs,
        )

    def bind_tools(
        self,
        tools: Sequence[BaseTool | dict[str, Any] | type],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ):
        # 这一步是 Agent 工具调用必需的能力
        return self.inner.bind_tools(
            tools,
            tool_choice=tool_choice,
            **kwargs,
        )


@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"{city}：晴天，30 摄氏度"


model = AgentSelf(
    inner=ChatDeepSeek(
        model="deepseek-v4-flash",
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL"),
    )
)

agent = create_agent(
    model=model,
    tools=[get_weather],
    system_prompt="你是中文助手，需要天气数据时调用工具。",
)

result = agent.invoke({
    "messages": [("user", "深圳天气怎么样？")]
})

print(result["messages"][-1].content)