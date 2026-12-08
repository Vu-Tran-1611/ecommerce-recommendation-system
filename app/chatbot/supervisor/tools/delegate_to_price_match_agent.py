from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.price_match.run_price_match_agent import run_price_match_agent
from app.chatbot.chat_context import ChatContext

LOGIN_MESSAGE = "Please log in to request a price match."


@tool(response_format="content_and_artifact")
def delegate_to_price_match_agent(request: str, runtime: ToolRuntime[ChatContext]) -> tuple[str, dict]:
    """Send a price-match request to the Price Match Agent.

    Use it when the user says a product is cheaper at another store, asks us to match a price, asks for a
    discount on a product, or says a product is too expensive. The store's rules decide, and our product and
    the other store's product are shown side by side below your answer.

    request -- The request rewritten as a clear standalone task with the product name or product_id and the
               other store if given (e.g. "Price match product_id 57; the shopper says Best Buy is cheaper").
    """
    # Guests have no shopper token, so answer without running the agent
    if not runtime.context or not runtime.context.cart_token:
        return LOGIN_MESSAGE, {"login_required": True}

    result = run_price_match_agent(request, runtime.context.cart_token)
    return result.message, {
        "price_match_id": result.price_match_id,
        "product_ids": result.product_ids,
        "login_required": result.login_required,
    }
