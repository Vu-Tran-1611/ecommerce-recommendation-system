from langchain_core.messages import HumanMessage

from app.chatbot.agents.store_policy.store_policy_agent import build_store_policy_agent


# Answer a store policy question and return the agent's final message
def run_store_policy_agent(request: str) -> str:
    store_policy_agent = build_store_policy_agent()
    result = store_policy_agent.invoke({"messages": [HumanMessage(content=request)]})
    return result["messages"][-1].content
