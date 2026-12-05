import json
from typing import Dict, Optional

import requests
from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.cart_manager.helpers.cart_api import SERVICE_ERROR, call_cart_api, error_text, short_item, short_totals
from app.chatbot.agents.cart_manager.helpers.pending_action import pending_add, waiting_content
from app.chatbot.chat_context import ChatContext
from app.chatbot.utils.laravel_api import laravel_get


@tool(response_format="content_and_artifact")
def add_to_cart(
    runtime: ToolRuntime[ChatContext],
    product_id: Optional[int] = None,
    name: Optional[str] = None,
    quantity: int = 1,
    variants: Optional[Dict[str, str]] = None,
) -> tuple[str, dict]:
    """Add a product to the shopper's cart right away.

    Use it only for a clear request to add a product. Prefer product_id when you know it; otherwise
    give the product name. Adding the same product and variants again raises the quantity by the
    given amount. To set an item already in the cart to an exact number, use update_quantity.

    product_id -- The product's id
    name -- The product name, when the id is unknown
    quantity -- How many to add (default 1)
    variants -- The chosen option per variant, written exactly as listed in variant_options,
                e.g. {"color": "Gray", "size": "M: 46kg-55kg"}. Never guess them: if they are
                required, the result lists the options.

    Results:
    added -- the new cart row is shown to the shopper as a card
    waiting_for_confirmation -- the name only partly matched; nothing was added, ask the shopper to confirm it
    ambiguous_name -- several products match; nothing was added, ask which one (shown as cards)
    waiting_for_confirmation with options to pick -- the product needs variants; the card lets the shopper pick them
    not_enough_stock, product_not_found -- nothing was added, explain or ask
    """
    if product_id is None and not name:
        return json.dumps({"error": "missing_product", "message": "Give a product_id or a name."}), {}

    # Look a name up first, so a partial match is confirmed instead of added
    if product_id is None:
        try:
            found = laravel_get("/api/ai/products/details", {"name": name, "limit": 5})
        except requests.RequestException:
            return SERVICE_ERROR, {}
        candidates = [{"product_id": p["product_id"], "name": p["name"]} for p in found["data"]]
        if not candidates:
            return json.dumps({"error": "product_not_found", "message": f'No product matches "{name}".'}), {}
        if len(candidates) > 1:
            return json.dumps({"error": "ambiguous_name", "candidates": candidates,
                               "next": "Nothing was added. Say you found several matches (shown as cards) "
                                       "and ask which one they would like to add."}), {
                "product_ids": [c["product_id"] for c in candidates]
            }
        # One partial match: ask the shopper to confirm it instead of adding it
        if found["match_type"] != "exact":
            match = candidates[0]
            pending = pending_add(match["product_id"], match["name"], quantity, variants)
            return waiting_content(pending["summary"]), {"pending_action": pending, "product_ids": [match["product_id"]]}
        product_id = candidates[0]["product_id"]

    body = {"product_id": product_id, "quantity": quantity}
    if variants:
        body["variants"] = variants
    status, data = call_cart_api(runtime.context, "POST", "/api/ai/cart/items", body=body)
    if status is None:
        return data, {}
    # Missing or unknown variants: let the shopper pick them on the product card instead of in text
    if data.get("error") == "variant_required":
        return pick_variants(product_id, quantity, variants)
    if status != 201:
        return error_text(data), {}

    content = json.dumps({"added": short_item(data["item"]), "cart": short_totals(data["cart"])})
    return content, {"cart_item_ids": [data["item"]["cart_item_id"]], "cart_changed": True}


# Wait for the shopper to pick the product's variants on the card; options they already named stay selected
def pick_variants(product_id: int, quantity: int, variants: Optional[Dict[str, str]]) -> tuple[str, dict]:
    try:
        found = laravel_get("/api/ai/products/details", {"product_id": product_id})
    except requests.RequestException:
        return SERVICE_ERROR, {}
    name = found["data"][0]["name"] if found["data"] else "this product"
    pending = pending_add(product_id, name, quantity, variants)
    content = json.dumps({
        "waiting_for_confirmation": pending["summary"],
        "next": "Nothing was added. The product card lets the shopper pick its options (size, color...). "
                "Finish the other clear tasks, then ask them to pick the options on the card and confirm. "
                "Do not list the options.",
    })
    return content, {"pending_action": pending, "product_ids": [product_id]}
