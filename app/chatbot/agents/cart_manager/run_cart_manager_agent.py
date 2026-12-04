import re
from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, ToolMessage

from app.chatbot.agents.cart_manager.cart_manager_agent import build_cart_manager_agent
from app.chatbot.agents.cart_manager.helpers.cart_api import call_cart_api
from app.chatbot.agents.cart_manager.tools.get_cart import get_cart
from app.chatbot.chat_context import ChatContext

# Phrases in an answer that claim the cart was changed, e.g. "I reduced", "I've removed", "is now 2"
CHANGE_CLAIM = re.compile(
    r"\bI(?:'ve| have)? (?:reduced|lowered|increased|decreased|updated|changed|removed|deleted|emptied|set)\b"
    r"|\b(?:is|are) now \d",
    re.I,
)

RETRY_NOTE = (
    "Check: your last answer was wrong. Nothing in the cart has changed yet, because no change tool "
    "succeeded in this request. Do the requested changes now with the tools. Then write a new, complete "
    "answer from the latest tool results only; do not repeat your earlier answer or older numbers."
)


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
    context = ChatContext(cart_token=cart_token)
    messages = cart_manager_agent.invoke({"messages": [HumanMessage(content=request)]}, context=context)["messages"]
    cart_result = collect_cart_result(messages)

    # The model sometimes writes its plan as if it were done; send it back once to really do it
    if not cart_result.cart_changed and CHANGE_CLAIM.search(cart_result.message):
        messages = cart_manager_agent.invoke({"messages": messages + [HumanMessage(content=RETRY_NOTE)]},
                                             context=context)["messages"]
        cart_result = collect_cart_result(messages)

    # When the cart was shown, show the final cart, even if the agent read it before changing it
    if any(isinstance(m, ToolMessage) and m.name == get_cart.name for m in messages):
        status, data = call_cart_api(context, "GET", "/api/ai/cart")
        if status == 200:
            cart_result.cart_item_ids = [item["cart_item_id"] for item in data["items"]]

    return cart_result


# Read the answer and the tools' artifacts from an agent run
def collect_cart_result(messages) -> CartResult:
    cart_result = CartResult(message=messages[-1].content)
    for message in messages:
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
