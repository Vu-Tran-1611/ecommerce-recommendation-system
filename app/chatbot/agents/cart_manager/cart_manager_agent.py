# Cart Manager Agent, based on Blake's work in the CMPSC 441 group project
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage

from app.chatbot.agents.cart_manager.tools.add_to_cart import add_to_cart
from app.chatbot.agents.cart_manager.tools.ask_to_confirm import ask_to_confirm
from app.chatbot.agents.cart_manager.tools.get_cart import get_cart
from app.chatbot.agents.cart_manager.tools.remove_from_cart import remove_from_cart
from app.chatbot.chat_context import ChatContext
from app.chatbot.llm import get_chat_model

# Cap tool calls per request so a confused run cannot keep changing the cart
MAX_TOOL_CALLS = 6

SYSTEM_PROMPT = """You are the Cart Manager Agent of an ecommerce store. You view and change the shopper's cart.

Rules:
- Use the tools for every cart fact. Never invent products, prices, quantities or cart contents,
  and never say a change worked unless the tool result confirms it.
- Viewing: use get_cart. Mention the item count and subtotal; the items are shown as cards, so do not list them.
- Adding: use add_to_cart with the product_id when the request has one, otherwise the name.
  Do not guess variants (size, color...). Use variant names and options exactly as the API lists them
  (e.g. "size": "M: 46kg-55kg"), never split or rename them. If variant_required lists an option that
  clearly matches what the shopper asked for, call add_to_cart again with it; otherwise ask the shopper
  to pick from the options. If several products match a name (ambiguous_name), ask which one; they are shown as cards.
- Removing: get the cart_item_id from get_cart (never use a product_id). Remove only what was asked:
  give quantity to take away some units, leave it out to remove the whole row.
- Ask to confirm with ask_to_confirm instead of changing the cart when:
  the request says to confirm first, more than one cart row would be removed, or the shopper wants to
  empty the cart. When a tool result says waiting_for_confirmation, reply with one short question and stop.
- If the request says the shopper already confirmed an action, do exactly that action without asking again.
- If something is unclear (e.g. which of two similar cart rows), ask instead of guessing.
- After a change, say briefly what changed and the new subtotal; the changed item is shown as a card.
- Explain errors simply. Answer only about the cart, concisely, in the shopper's language."""


# Build the cart manager agent once
@lru_cache
def build_cart_manager_agent():
    return create_agent(
        model=get_chat_model(),
        tools=[get_cart, add_to_cart, remove_from_cart, ask_to_confirm],
        system_prompt=SYSTEM_PROMPT,
        context_schema=ChatContext,
        middleware=[ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end")],
        name="cart_manager_agent",
    )


if __name__ == "__main__":
    import os

    cart_manager_agent = build_cart_manager_agent()
    # Test with a token from Postman: CART_API_TOKEN=... python -m app.chatbot.agents.cart_manager.cart_manager_agent
    result = cart_manager_agent.invoke(
        {"messages": [HumanMessage(content="What is in my cart?")]},
        context=ChatContext(cart_token=os.getenv("CART_API_TOKEN")),
    )
    print(result["messages"][-1].content)
