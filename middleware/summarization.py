from langchain.agents import create_agent
from langchain.agents.middleware import SummarizationMiddleware


messages = []

### https://docs.langchain.com/oss/python/langchain/middleware/built-in#summarization
agent = create_agent(
    model="gpt-5.5",
    tools=[your_weather_tool, your_calculator_tool],
    middleware=[
        SummarizationMiddleware(
            model="gpt-5.4-mini",
            trigger=("tokens", 4000),
            keep=("messages", 20),
        ),
    ],
)

agent.invoke({
    "messages": messages
})