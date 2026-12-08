import json

from langchain.tools import tool
from tavily import InvalidAPIKeyError, UsageLimitExceededError

from app.chatbot.agents.price_match.helpers.competitor_search import search_listings


@tool
def search_competitors(product_name: str, brand: str | None = None) -> str:
    """Search major US retailers for listings of our product, with each listing's price text and condition.

    product_name -- Our product's full name from find_product
    brand -- Our product's brand, if known

    Returns up to 3 listings with listing_id, retailer, title, prices_on_page and a summary of the page.
    """
    try:
        listings = search_listings(product_name, brand)
    except (InvalidAPIKeyError, UsageLimitExceededError):
        return "The price search is not available right now. Tell the shopper to try again later."
    except Exception:  # noqa: BLE001 - any search failure means no listings to compare
        return "The price search failed. Tell the shopper to try again later."

    if not listings:
        return "No listings of this product were found at the retailers we match. Tell the shopper we could not find one."

    return json.dumps([{key: listing[key] for key in ("listing_id", "retailer", "title", "prices_on_page", "summary")}
                       for listing in listings])
