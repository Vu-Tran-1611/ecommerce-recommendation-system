import json
import re

from langchain.tools import ToolRuntime, tool

from app.chatbot.agents.price_match.helpers.competitor_search import find_listing
from app.chatbot.chat_context import ChatContext
from app.chatbot.utils.laravel_api import laravel_cart_request

LOGIN_REQUIRED = "The shopper is not logged in. Ask them to log in to request a price match."


@tool(response_format="content_and_artifact")
def request_price_match(
    product_id: int,
    listing_id: str,
    price: float,
    runtime: ToolRuntime[ChatContext],
    condition: str | None = None,
    description: str | None = None,
) -> tuple[str, dict]:
    """Ask the store to match a competitor listing's price. The store's rules decide, not you.

    product_id -- Our product's id from find_product
    listing_id -- The chosen listing's id from search_competitors
    price -- The listing's own price for this item, copied from its prices_on_page (e.g. 279.99)
    condition -- The listing's condition when it says one (e.g. "New", "Renewed", "Used")
    description -- One short sentence (at most 25 words) describing the listed item, using only its title and summary

    Returns the store's decision: status (approved or refused) and the message to tell the shopper.
    """
    listing = find_listing(listing_id)
    if not listing:
        return "This listing_id is unknown or too old. Search the retailers again.", {}
    # The price must be one the listing really shows, never one the model made up
    shown = {float(re.sub(r"[^\d.]", "", text)) for text in re.findall(r"\$\s?\d[\d,]*(?:\.\d{2})?", listing["text"])}
    if round(price, 2) not in shown:
        return "This price does not appear on the listing. Copy the listing's own price from prices_on_page.", {}

    if not runtime.context or not runtime.context.cart_token:
        return LOGIN_REQUIRED, {"login_required": True}
    try:
        status, data = laravel_cart_request("POST", "/api/ai/price-match", runtime.context.cart_token, body={
            "product_id": product_id,
            "retailer": listing["retailer"],
            "retailer_url": listing["retailer_url"],
            "title": listing["title"],
            "price": price,
            "condition": condition,
            "description": (description or "")[:300] or None,
            "image_url": listing["image_url"],
        })
    except Exception:  # noqa: BLE001 - the store could not be reached
        return "The store service is not available right now. Tell the shopper to try again later.", {}
    if status == 401:
        return LOGIN_REQUIRED, {"login_required": True}
    if status != 200 or not data.get("success"):
        return data.get("message") or "The store could not check this price match.", {}

    return json.dumps({"status": data["status"], "message": data["message"]}), {"price_match_id": data["price_match_id"]}
