from langchain.tools import tool

from app.chatbot.agents.store_policy.run_store_policy_agent import run_store_policy_agent


@tool
def delegate_to_store_policy_agent(request: str) -> str:
    """Send a store policy question to the Store Policy Agent.

    Use it for questions about shipping, returns, refunds, warranty, payments,
    order cancellation, customer support, FAQ, privacy, terms or the store itself.

    request -- The user's policy question, rewritten as a clear standalone question.
    """
    return run_store_policy_agent(request)
