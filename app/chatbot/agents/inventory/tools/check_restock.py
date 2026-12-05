from langchain.tools import tool

from app.chatbot.agents.inventory.helpers.inventory_api import lookup, tool_result
from app.chatbot.utils.formatting import long_date


@tool(response_format="content_and_artifact")
def check_restock(
    product_name: str | None = None,
    product_id: int | None = None,
    quantity: int | None = None,
) -> tuple[str, dict]:
    """Check when a product will be restocked: its next scheduled delivery date and quantity.

    product_name -- The product name as the shopper wrote it (used when there is no product_id)
    product_id -- The product id, when known
    quantity -- How many units the shopper wants, if they said

    Returns match_type (exact or partial) and products with product_id, name, stock, restock
    ({date, quantity}, or null when no delivery is scheduled) and enough_after_restock
    (set when a quantity was given and a delivery is scheduled).
    """
    data = lookup("/api/ai/products/restock", product_id, product_name, quantity)
    if isinstance(data, str):
        return data, {}

    products = []
    for item in data["data"]:
        restock = item["restock"]
        product = {
            "product_id": item["product_id"],
            "name": item["name"],
            "stock": item["current_stock"],
            "restock": {"date": long_date(restock["expected_date"]), "quantity": restock["quantity"]} if restock else None,
        }
        if restock is None:
            product["note"] = item["message"]
        if item["enough_after_restock"] is not None:
            product["enough_after_restock"] = item["enough_after_restock"]
        products.append(product)

    return tool_result(data, products)
