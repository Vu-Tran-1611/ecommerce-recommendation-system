from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, ToolMessage

from app.chatbot.agents.cart_manager.cart_manager_agent import build_cart_manager_agent
from app.chatbot.chat_context import ChatContext


# What the cart manager returns: its answer and what the website should show
@dataclass
class CartResult:
    message: str
    cart_item_ids: list[int] = field(default_factory=list)
    product_ids: list[int] = field(default_factory=list)
    pending_action: dict | None = None
    cart_changed: bool = False


# Run a cart task for the shopper who owns the token and collect the tools' results
def run_cart_manager_agent(request: str, cart_token: str) -> CartResult:
    cart_manager_agent = build_cart_manager_agent()
    result = cart_manager_agent.invoke(
        {"messages": [HumanMessage(content=request)]},
        context=ChatContext(cart_token=cart_token),
    )

    cart_result = CartResult(message=result["messages"][-1].content)
    for message in result["messages"]:
        if not isinstance(message, ToolMessage) or not message.artifact:
            continue
        artifact = message.artifact
        # Later tool results win, e.g. get_cart after add_to_cart shows the whole cart
        if "cart_item_ids" in artifact:
            cart_result.cart_item_ids = artifact["cart_item_ids"]
        if "product_ids" in artifact:
            cart_result.product_ids = artifact["product_ids"]
        if artifact.get("pending_action"):
            cart_result.pending_action = artifact["pending_action"]
        cart_result.cart_changed = cart_result.cart_changed or artifact.get("cart_changed", False)

    return cart_result
