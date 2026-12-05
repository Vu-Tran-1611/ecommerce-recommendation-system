import json

import requests

from app.chatbot.utils.laravel_api import laravel_get

SERVICE_ERROR = "The inventory service is not available right now. Tell the shopper to try again later."
NOT_FOUND = "No product matches this name. Ask the shopper to check the name."


# Look up products by id or name on a Laravel inventory API; return the API body or an error text
def lookup(path: str, product_id: int | None, product_name: str | None, quantity: int | None) -> dict | str:
    if not product_id and not (product_name or "").strip():
        return "Give a product_id or a product_name."

    params = {"product_id": product_id} if product_id else {"name": product_name.strip()}
    if quantity:
        params["quantity"] = quantity
    try:
        data = laravel_get(path, params)
    except requests.RequestException:
        return SERVICE_ERROR

    return data if data.get("found") else NOT_FOUND


# Build a tool result: text for the model, and the products to show as cards with their stock
def tool_result(data: dict, products: list[dict]) -> tuple[str, dict]:
    ids = [product["product_id"] for product in products]
    content = {"match_type": data["match_type"], "products": products}
    if data["match_type"] == "partial" and len(products) == 1:
        content["note"] = "Only this product matches the name: answer for it and use its full name."
    elif data["match_type"] == "partial":
        content["note"] = ("The name only partly matched. Ask the shopper which of these products they mean; "
                           "they are shown as cards, so do not list them.")
    return json.dumps(content), {"product_ids": ids, "stock_product_ids": ids}
