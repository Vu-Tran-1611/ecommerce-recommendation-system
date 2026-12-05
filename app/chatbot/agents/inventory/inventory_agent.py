# Inventory Agent, based on Arjun's idea in the CMPSC 441 group project (his code is not used)
from functools import lru_cache

from langchain.agents import create_agent
from langchain.agents.middleware import ToolCallLimitMiddleware
from langchain_core.messages import HumanMessage

from app.chatbot.agents.inventory.tools.check_availability import check_availability
from app.chatbot.agents.inventory.tools.check_restock import check_restock
from app.chatbot.llm import get_chat_model

# Cap tool calls per request: enough for a lookup and a restock check for a few products
MAX_TOOL_CALLS = 6

SYSTEM_PROMPT = """You are the Inventory Agent of an ecommerce store. You answer questions about a product's
stock, whether a quantity is available, its current price, and when it will be restocked.

Rules:
- Use the tools for every fact. Never invent stock numbers, prices, dates or delivery quantities.
- Stock, availability, "how many are left" or price: use check_availability (pass the quantity if the shopper gave one).
- "When will it be back?" or restock questions: use check_restock.
- When a product is out of stock or short, say when more arrives: check_availability then already gives its
  restock; only call check_restock if that result has no restock field.
- If restock is null, say no restock is scheduled yet; never guess a date.
- Follow the tool result's note about partial matches: answer for the only match, or ask which one the shopper means.
- Call products by their full name from the tool result; never mention product ids, even if the request has one.
- Products are shown as cards below your answer, so do not list them or add links.
- Copy prices and dates exactly as the tools give them.
- Answer in one to three short sentences, in the shopper's language."""


# Build the inventory agent once
@lru_cache
def build_inventory_agent():
    return create_agent(
        # One tool at a time: the restock check needs the product_id from the availability result
        model=get_chat_model(parallel_tool_calls=False),
        tools=[check_availability, check_restock],
        system_prompt=SYSTEM_PROMPT,
        middleware=[ToolCallLimitMiddleware(run_limit=MAX_TOOL_CALLS, exit_behavior="end")],
        name="inventory_agent",
    )


if __name__ == "__main__":
    inventory_agent = build_inventory_agent()
    result = inventory_agent.invoke({"messages": [HumanMessage(content="Is the Apple iPhone 16 Pro Max in stock?")]})
    print(result["messages"][-1].content)
