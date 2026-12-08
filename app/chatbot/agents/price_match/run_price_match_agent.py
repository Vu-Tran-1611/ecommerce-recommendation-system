from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, ToolMessage

from app.chatbot.agents.price_match.price_match_agent import build_price_match_agent
from app.chatbot.chat_context import ChatContext


# What the price match agent returns: its answer, the store's decision to show as cards, and products to pick from
@dataclass
class PriceMatchResult:
    message: str
    price_match_id: int | None = None
    product_ids: list[int] = field(default_factory=list)
    login_required: bool = False


# Run a price-match request for the shopper who owns the token and collect the tools' results
def run_price_match_agent(request: str, cart_token: str | None) -> PriceMatchResult:
    messages = build_price_match_agent().invoke(
        {"messages": [HumanMessage(content=request)]}, context=ChatContext(cart_token=cart_token)
    )["messages"]

    result = PriceMatchResult(message=messages[-1].content)
    for message in messages:
        if isinstance(message, ToolMessage) and message.artifact:
            result.price_match_id = message.artifact.get("price_match_id") or result.price_match_id
            result.product_ids = message.artifact.get("product_ids") or result.product_ids
            result.login_required = result.login_required or message.artifact.get("login_required", False)
    return result
