import json
from typing import Dict, List, Literal, Optional

import requests
from langchain.tools import ToolRuntime, tool
from pydantic import BaseModel, Field

from app.chatbot.agents.cart_manager.helpers.cart_api import SERVICE_ERROR, call_cart_api, error_text
from app.chatbot.agents.cart_manager.helpers.pending_action import pending_add, waiting_content
from app.chatbot.chat_context import ChatContext
from app.chatbot.utils.laravel_api import laravel_get


class RemoveItem(BaseModel):
    cart_item_id: int
    quantity: Optional[int] = Field(default=None, description="Units to take away; leave out to remove the whole row")


@tool(response_format="content_and_artifact")
def ask_to_confirm(
    runtime: ToolRuntime[ChatContext],
    action: Literal["add", "remove", "empty_cart"],
    product_id: Optional[int] = None,
    quantity: int = 1,
    variants: Optional[Dict[str, str]] = None,
    items: Optional[List[RemoveItem]] = None,
) -> tuple[str, dict]:
    """Ask the shopper to confirm a cart change instead of doing it. Nothing changes until they confirm.

    Use it when the request says to confirm first, when a product name only partly matched,
    when removing more than one cart row, or when emptying the cart.
    The shopper sees Confirm and Cancel buttons with cards of the products involved.

    action -- "add" one product, "remove" some cart rows, or "empty_cart" to remove every row
    product_id, quantity, variants -- For "add": the product, how many, and the chosen variants if known
    items -- For "remove": the cart rows from get_cart, each with an optional quantity to take away
    """
    if action == "add":
        if product_id is None:
            return json.dumps({"error": "missing_product", "message": "Give the product_id to add."}), {}
        try:
            found = laravel_get("/api/ai/products/details", {"product_id": product_id})
        except requests.RequestException:
            return SERVICE_ERROR, {}
        if not found["data"]:
            return json.dumps({"error": "product_not_found", "message": "No product has this id."}), {}
        pending = pending_add(product_id, found["data"][0]["name"], quantity, variants)
        cards = {"product_ids": [product_id]}
    else:
        # Check the rows against the real cart, so only items the shopper has can be confirmed
        status, data = call_cart_api(runtime.context, "GET", "/api/ai/cart")
        if status is None:
            return data, {}
        if status != 200:
            return error_text(data), {}
        rows = {item["cart_item_id"]: item for item in data["items"]}
        if action == "empty_cart":
            items = [RemoveItem(cart_item_id=row_id) for row_id in rows]
        if not items:
            return json.dumps({"error": "nothing_to_remove", "message": "The cart has no matching items."}), {}
        unknown = [item.cart_item_id for item in items if item.cart_item_id not in rows]
        if unknown:
            return json.dumps({"error": "item_not_found", "message": f"Not in the cart: {unknown}. Call get_cart."}), {}
        parts = [f"{item.quantity} x {rows[item.cart_item_id]['name']}" if item.quantity
                 else rows[item.cart_item_id]["name"] for item in items]
        pending = {"type": "remove", "items": [item.model_dump() for item in items],
                   "summary": "remove " + ", ".join(parts)}
        cards = {"cart_item_ids": [item.cart_item_id for item in items]}

    return waiting_content(pending["summary"]), {"pending_action": pending, **cards}
