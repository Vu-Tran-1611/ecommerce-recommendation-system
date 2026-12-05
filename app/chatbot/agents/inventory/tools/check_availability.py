from langchain.tools import tool

from app.chatbot.agents.inventory.helpers.inventory_api import lookup, tool_result
from app.chatbot.utils.formatting import long_date, money


@tool(response_format="content_and_artifact")
def check_availability(
    product_name: str | None = None,
    product_id: int | None = None,
    quantity: int | None = None,
) -> tuple[str, dict]:
    """Check a product's current stock and price, and whether a quantity is available.

    product_name -- The product name as the shopper wrote it (used when there is no product_id)
    product_id -- The product id, when known
    quantity -- How many units the shopper wants, if they said

    Returns match_type (exact or partial) and products with product_id, name, stock, in_stock,
    price, regular_price (set when on sale) and enough_in_stock (set when a quantity was given).
    When the one matching product is out of stock or short, restock ({date, quantity} or null) is added too.
    """
    data = lookup("/api/ai/products/availability", product_id, product_name, quantity)
    if isinstance(data, str):
        return data, {}

    products = []
    for item in data["data"]:
        product = {
            "product_id": item["id"],
            "name": item["name"],
            "stock": item["qty"],
            "in_stock": item["in_stock"],
            "price": money(item["current_price"]),
        }
        if item["is_on_sale"]:
            product["regular_price"] = money(item["price"])
        if "enough_in_stock" in item:
            product["enough_in_stock"] = item["enough_in_stock"]
        products.append(product)

    # Add the next delivery for a single product that cannot fill the order, so no second call is needed
    if len(products) == 1 and (not products[0]["in_stock"] or products[0].get("enough_in_stock") is False):
        add_restock(products[0], quantity)

    return tool_result(data, products)


# Add the product's next delivery from the restock API
def add_restock(product: dict, quantity: int | None) -> None:
    data = lookup("/api/ai/products/restock", product["product_id"], None, quantity)
    if isinstance(data, str):
        return
    item = data["data"][0]
    restock = item["restock"]
    product["restock"] = {"date": long_date(restock["expected_date"]), "quantity": restock["quantity"]} if restock else None
    if item["enough_after_restock"] is not None:
        product["enough_after_restock"] = item["enough_after_restock"]
