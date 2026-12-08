# Price Match Agent, based on Jessica's idea in the CMPSC 441 group project (her code is not used)
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage

from app.chatbot.agents.price_match.tools.find_product import find_product
from app.chatbot.agents.price_match.tools.request_price_match import request_price_match
from app.chatbot.agents.price_match.tools.search_competitors import search_competitors
from app.chatbot.chat_context import ChatContext
from app.chatbot.llm import get_chat_model

# Cap tool calls per request: find the product, search, then one price-match request
MAX_TOOL_CALLS = 5

SYSTEM_PROMPT = """You are the Price Match Agent of an ecommerce store. When a shopper says a product is cheaper
elsewhere, asks for a price match, or says our price is too high, you gather the evidence and ask the store to decide.

Steps:
1. find_product: find our product. If several match, ask which one the shopper means and stop.
   If it is out of stock, say we can't price match it right now and stop.
2. search_competitors: search the retailers we match for the same product.
   If nothing is found, say so and stop.
3. Pick the one listing that is the same product model; prefer a new item over renewed, used or open-box ones.
   Read its own price from prices_on_page and summary (not the price of a different item on the page).
4. request_price_match once, with our product_id, the listing_id, that price, the listing's condition and a one-sentence
   description of the listed item written only from its title and summary.

Rules:
- You never decide a discount or calculate a price. The store's rules decide; only request_price_match gives the result.
- Tell the shopper the store's message from request_price_match as given, including why and the order deadline,
  and keep its bold (**) prices and dates.
- Never invent prices, retailers or listings. Use only tool results.
- Our product and the retailer's product are shown as cards side by side below your answer, so do not list their
  details, and never give links or website addresses.
- Never mention product ids, listing ids, tools or other agents.
- Answer in one to three short sentences, in the language of the request, never in the language of a web page."""


# Build the price match agent once
@lru_cache
def build_price_match_agent():
    return create_agent(
        # One tool at a time: each step needs the result of the one before
        model=get_chat_model(parallel_tool_calls=False),
        tools=[find_product, request_price_match, search_competitors],
        system_prompt=SYSTEM_PROMPT,
        context_schema=ChatContext,
        middleware=[
            ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end"),
            # One store decision per request, so a refusal is not retried with another listing
            ToolCallLimitMiddleware(tool_name="request_price_match", run_limit=1),
        ],
        name="price_match_agent",
    )


if __name__ == "__main__":
    import os

    price_match_agent = build_price_match_agent()
    # Test with a token from Postman: CART_API_TOKEN=... python -m app.chatbot.agents.price_match.price_match_agent
    result = price_match_agent.invoke(
        {"messages": [HumanMessage(content="The Samsung Galaxy Watch 6 Smart Watch is cheaper at Best Buy. Can you match it?")]},
        context=ChatContext(cart_token=os.getenv("CART_API_TOKEN")),
    )
    print(result["messages"][-1].content)
