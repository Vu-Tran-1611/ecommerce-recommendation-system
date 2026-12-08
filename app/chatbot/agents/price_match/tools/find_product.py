import json

import requests
from langchain.tools import tool

from app.chatbot.utils.formatting import money
from app.chatbot.utils.laravel_api import laravel_get


@tool(response_format="content_and_artifact")
def find_product(product_name: str | None = None, product_id: int | None = None) -> tuple[str, dict]:
    """Find our store's product and its current price before comparing it with other retailers.

    product_name -- The product name as the shopper wrote it (used when there is no product_id)
    product_id -- The product id, when known

    Returns match_type (exact or partial) and products with product_id, name, brand, price and in_stock.
    """
    if not product_id and not (product_name or "").strip():
        return "Give a product_id or a product_name.", {}

    params = {"product_id": product_id} if product_id else {"name": product_name.strip(), "limit": 5}
    try:
        data = laravel_get("/api/ai/products/details", params)
    except requests.RequestException:
        return "The store service is not available right now. Tell the shopper to try again later.", {}
    if not data.get("found"):
        return "No product in our store matches this name. Ask the shopper to check the name.", {}

    products = [{
        "product_id": item["product_id"],
        "name": item["name"],
        "brand": item.get("brand"),
        "price": money(item["current_price"]),
        "in_stock": item["in_stock"],
    } for item in data["data"]]
    content = {"match_type": data["match_type"], "products": products}
    if len(products) > 1:
        content["note"] = "Several products match: ask the shopper which one they mean; they are shown as cards."
    # Show the matches as cards only when the shopper has to pick one
    return json.dumps(content), {"product_ids": [p["product_id"] for p in products] if len(products) > 1 else []}
