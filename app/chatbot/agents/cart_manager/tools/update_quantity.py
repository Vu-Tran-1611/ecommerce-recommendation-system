import json

from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.cart_manager.helpers.cart_api import call_cart_api, error_text, short_item, short_totals
from app.chatbot.chat_context import ChatContext


@tool(response_format="content_and_artifact")
def update_quantity(runtime: ToolRuntime[ChatContext], cart_item_id: int, quantity: int) -> tuple[str, dict]:
    """Set a cart row to an exact quantity, e.g. "make it 2", "change the iPad to 3", "one more keyboard".

    Get the cart_item_id and current quantity from get_cart first. For "one more" or "two fewer",
    work out the new total yourself (current quantity plus or minus the change).

    cart_item_id -- The cart row to change
    quantity -- The new total quantity, at least 1 (to remove the row, use remove_from_cart)
    """
    status, data = call_cart_api(runtime.context, "PATCH", f"/api/ai/cart/items/{cart_item_id}",
                                 body={"quantity": quantity})
    if status is None:
        return data, {}
    if status != 200:
        return error_text(data), {}

    content = json.dumps({"updated": short_item(data["item"]), "cart": short_totals(data["cart"])})
    return content, {"cart_item_ids": [data["item"]["cart_item_id"]], "cart_changed": True}
