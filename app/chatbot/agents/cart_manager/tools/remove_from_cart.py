import json
from typing import Optional

from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.cart_manager.helpers.cart_api import call_cart_api, error_text, short_item, short_totals
from app.chatbot.chat_context import ChatContext


@tool(response_format="content_and_artifact")
def remove_from_cart(
    runtime: ToolRuntime[ChatContext],
    cart_item_id: int,
    quantity: Optional[int] = None,
) -> tuple[str, dict]:
    """Remove one cart row right away, or lower its quantity.

    Use it only for a clear request to remove one item or take some units away. Get the
    cart_item_id from get_cart first; never use a product_id here. To set an exact number
    ("make it 2"), use update_quantity instead.

    cart_item_id -- The cart row to change
    quantity -- How many units to take away (not the new total). Leave it out to remove the whole row.
    """
    params = {"quantity": quantity} if quantity else None
    status, data = call_cart_api(runtime.context, "DELETE", f"/api/ai/cart/items/{cart_item_id}", params=params)
    if status is None:
        return data, {}
    if status != 200:
        return error_text(data), {}

    item = short_item(data["item"]) if data["item"] else None
    content = json.dumps({"removed": data["removed"], "item": item, "cart": short_totals(data["cart"])})
    # Show the row only when it is still in the cart with a lower quantity
    return content, {"cart_item_ids": [item["cart_item_id"]] if item else [], "cart_changed": True}
