from langchain_core.messages import ToolMessage

from app.chatbot.supervisor.tools.delegate_to_cart_manager_agent import delegate_to_cart_manager_agent
from app.chatbot.supervisor.tools.delegate_to_inventory_agent import delegate_to_inventory_agent
from app.chatbot.supervisor.tools.delegate_to_price_match_agent import delegate_to_price_match_agent
from app.chatbot.supervisor.tools.delegate_to_product_search_agent import delegate_to_product_search_agent

# Delegates whose artifacts can hold product IDs for cards
PRODUCT_DELEGATES = {
    delegate_to_cart_manager_agent.name,
    delegate_to_inventory_agent.name,
    delegate_to_price_match_agent.name,
    delegate_to_product_search_agent.name,
}


# Return the artifacts of one or more delegate tools, in order
def delegate_artifacts(messages, tool_names: set[str]) -> list[dict]:
    return [
        message.artifact or {}
        for message in messages
        if isinstance(message, ToolMessage) and message.name in tool_names
    ]


# Collect one list field from the delegates' artifacts, without duplicates
def collect_artifact_values(messages, field: str, tool_names: set[str]) -> list:
    values = []
    for artifact in delegate_artifacts(messages, tool_names):
        for value in artifact.get(field) or []:
            if value not in values:
                values.append(value)
    return values


# Collect product IDs from a supervisor run
def collect_product_ids(messages) -> list[int]:
    return collect_artifact_values(messages, "product_ids", PRODUCT_DELEGATES)


# Collect products whose cards should show a stock line
def collect_stock_product_ids(messages) -> list[int]:
    return collect_artifact_values(messages, "stock_product_ids", {delegate_to_inventory_agent.name})


# Collect categories the user should narrow down with subcategory buttons
def collect_narrow_categories(messages) -> list[str]:
    return collect_artifact_values(messages, "narrow_categories", {delegate_to_product_search_agent.name})


# Collect what the cart manager did: cart rows to show, a pending action, changes, login needs,
# and whether it read the cart at all (an answer about an empty cart still depends on the cart)
def collect_cart_result(messages) -> dict:
    cart = {"cart_item_ids": [], "pending_action": None, "cart_changed": False, "login_required": False,
            "cart_checked": False}
    for artifact in delegate_artifacts(messages, {delegate_to_cart_manager_agent.name}):
        cart["cart_checked"] = True
        cart["cart_item_ids"] = artifact.get("cart_item_ids") or cart["cart_item_ids"]
        cart["pending_action"] = artifact.get("pending_action") or cart["pending_action"]
        cart["cart_changed"] = cart["cart_changed"] or artifact.get("cart_changed", False)
        cart["login_required"] = cart["login_required"] or artifact.get("login_required", False)
    return cart


# Collect the price match the store decided, and whether the shopper must log in to ask
def collect_price_match(messages) -> dict:
    result = {"price_match_id": None, "login_required": False}
    for artifact in delegate_artifacts(messages, {delegate_to_price_match_agent.name}):
        result["price_match_id"] = artifact.get("price_match_id") or result["price_match_id"]
        result["login_required"] = result["login_required"] or artifact.get("login_required", False)
    return result
