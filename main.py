
from typing import List

from pydantic import BaseModel, Field
from dotenv import load_dotenv

from langchain.agents import create_agent
from langchain_core.messages import HumanMessage
from langchain_tavily import TavilySearch
from langchain_groq import ChatGroq

load_dotenv()


# 1. Define Pydantic schemas

class Source(BaseModel):
    """Schema for a source used by the agent."""

    url: str = Field(description="The URL of the source")


class AgentResponse(BaseModel):
    """Schema for agent response with answer and sources."""

    answer: str = Field(description="The agent's answer to the query")

    sources: List[Source] = Field(
        default_factory=list,
        description="List of sources used to generate the answer"
    )


# 2. Initialize Groq model

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)


# 3. Initialize Tavily

tools = [TavilySearch()]


# 4. Create research agent WITHOUT response_format

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a research assistant. "
        "Use Tavily Search to research the user's question. "
        "Provide a detailed answer based on search results. "
        "Include the actual source URLs in your answer. "
        "Never invent URLs."
    )
)


# 5. Create a separate structured output model

structured_llm = llm.with_structured_output(
    AgentResponse,
    method="json_schema"
)


# 6. Main function

def main():

    question = "What is the latest news about AI in healthcare?"

    # First call: Research using Tavily
    research_result = agent.invoke({
        "messages": [
            HumanMessage(content=question)
        ]
    })

    research_answer = research_result["messages"][-1].content

    print("\nResearch completed!")

    # Second call: Convert research into Pydantic output
    final_response = structured_llm.invoke(
        f"""
        Convert the following research into the required schema.

        User question:
        {question}

        Research:
        {research_answer}

        Extract only URLs that actually appear in the research.
        Do not invent URLs.
        """
    )

    print("\nAnswer:")
    print(final_response.answer)

    print("\nSources:")

    for source in final_response.sources:
        print(source.url)


if __name__ == "__main__":
    main()
