from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.cart_manager.run_cart_manager_agent import run_cart_manager_agent
from app.chatbot.chat_context import ChatContext

LOGIN_MESSAGE = "Please log in to view or change your cart."


@tool(response_format="content_and_artifact")
def delegate_to_cart_manager_agent(request: str, runtime: ToolRuntime[ChatContext]) -> tuple[str, dict]:
    """Send a shopping cart task to the Cart Manager Agent.

    Use it when the user wants to see their cart, add products to it, remove products from it,
    or change quantities, even when the product is vague (e.g. "can you add hoodie" -> "Add 1 hoodie"):
    it searches the product itself and asks which one. Cart items and added products are shown as cards below your answer.

    request -- The cart task rewritten as a clear standalone task, with product ids when known
               (e.g. "Add product_id 216, quantity 1").
    """
    # Guests have no cart token, so answer without running the agent
    if not runtime.context or not runtime.context.cart_token:
        return LOGIN_MESSAGE, {"login_required": True}

    cart_result = run_cart_manager_agent(request, runtime.context.cart_token)
    return cart_result.message, {
        "cart_item_ids": cart_result.cart_item_ids,
        "product_ids": cart_result.product_ids,
        "pending_action": cart_result.pending_action,
        "cart_changed": cart_result.cart_changed,
    }
