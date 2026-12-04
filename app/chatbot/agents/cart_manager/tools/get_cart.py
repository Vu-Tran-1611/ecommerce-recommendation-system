import json

from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.cart_manager.helpers.cart_api import call_cart_api, error_text, short_item
from app.chatbot.chat_context import ChatContext


@tool(response_format="content_and_artifact")
def get_cart(runtime: ToolRuntime[ChatContext]) -> tuple[str, dict]:
    """Get the shopper's current cart: every item with quantity and prices, plus the subtotal.

    Use it when the shopper wants to see their cart or its total, and before removing or
    changing an item whose cart_item_id you do not know yet.
    Each item has a cart_item_id (one cart row, used for removing) and a product_id (the product).
    The same product with different variants is a separate row.
    The cart items are shown to the shopper as cards below your answer.
    """
    status, data = call_cart_api(runtime.context, "GET", "/api/ai/cart")
    if status is None:
        return data, {}
    if status != 200:
        return error_text(data), {}

    items = [short_item(item) for item in data["items"]]
    content = json.dumps({"count": data["count"], "total_quantity": data["total_quantity"],
                          "subtotal": data["subtotal"], "items": items})
    return content, {"cart_item_ids": [item["cart_item_id"] for item in items]}
