from langchain.tools import tool

from app.chatbot.agents.inventory.run_inventory_agent import run_inventory_agent


@tool(response_format="content_and_artifact")
def delegate_to_inventory_agent(request: str) -> tuple[str, dict]:
    """Send a stock question about a specific product to the Inventory Agent.

    Use it when the user asks whether a named product is in stock or available, how many are left,
    whether a quantity is available (e.g. "do you have 10 Takis?"), its current price, or when it will
    be restocked or back in stock. The products are shown as cards with their stock below your answer.
    Not for browsing a category (e.g. "do you have hoodies?"): that is a product search.

    request -- The stock question rewritten as a clear standalone task, with the product name or
               product_id and the quantity when given (e.g. "Is product_id 189 in stock? When is it restocked?").
    """
    inventory_result = run_inventory_agent(request)
    # Show the products as cards, with a stock line on each
    return inventory_result.message, {
        "product_ids": inventory_result.product_ids,
        "stock_product_ids": inventory_result.product_ids,
    }
