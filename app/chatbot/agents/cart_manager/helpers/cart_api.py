import json

import requests

from app.chatbot.chat_context import ChatContext
from app.chatbot.utils.laravel_api import laravel_cart_request

LOGIN_REQUIRED = "The shopper is not logged in, so the cart cannot be used. Ask them to log in first."
SERVICE_ERROR = "The cart service is not available right now. Ask the shopper to try again later."


# Call the cart API with the token from the hidden context; return (status, data) or (None, error text)
def call_cart_api(context: ChatContext, method: str, path: str, **kwargs) -> tuple[int | None, dict | str]:
    if not context or not context.cart_token:
        return None, LOGIN_REQUIRED
    try:
        status, data = laravel_cart_request(method, path, context.cart_token, **kwargs)
    except requests.RequestException:
        return None, SERVICE_ERROR
    if status == 401:
        return None, LOGIN_REQUIRED
    return status, data


# Format a price as text like "$1,199" or "$36.50", so the model copies it instead of formatting it
def money(value: float) -> str:
    return f"${value:,.0f}" if float(value).is_integer() else f"${value:,.2f}"


# Keep only what the model needs from a cart item
def short_item(item: dict) -> dict:
    return {
        "cart_item_id": item["cart_item_id"],
        "product_id": item["product_id"],
        "name": item["name"],
        "variants": item.get("variants") or {},
        "quantity": item["quantity"],
        "unit_price": money(item["unit_price"]),
        "line_total": money(item["line_total"]),
    }


# Summarize cart totals with a formatted subtotal
def short_totals(cart: dict) -> dict:
    return {"rows": cart["count"], "total_quantity": cart["total_quantity"], "subtotal": money(cart["subtotal"])}


# Turn an API error into short text for the model, keeping options it can offer the shopper
def error_text(data: dict) -> str:
    error = {"error": data.get("error", "error"), "message": data.get("message", "The request failed.")}
    if data.get("variant_options"):
        error["variant_options"] = data["variant_options"]
    if data.get("available_qty") is not None:
        error["available_qty"] = data["available_qty"]
    if data.get("candidates"):
        error["candidates"] = [{"product_id": c["product_id"], "name": c["name"]} for c in data["candidates"]]
    return json.dumps(error)
