import os

import requests
from dotenv import load_dotenv

load_dotenv()

LARAVEL_API_URL = os.getenv("LARAVEL_API_URL")
AI_SERVICE_KEY = os.getenv("AI_SERVICE_KEY", "")
REQUEST_TIMEOUT_SECONDS = 10


# Call a Laravel AI API endpoint with the service key
def laravel_get(path: str, params: dict | None = None) -> dict:
    response = requests.get(
        f"{LARAVEL_API_URL}{path}",
        params=params,
        headers={"X-AI-Service-Key": AI_SERVICE_KEY, "Accept": "application/json"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    return response.json()


# Call a Laravel cart API endpoint as the shopper who owns the token; return the status code and JSON body
def laravel_cart_request(
    method: str,
    path: str,
    token: str,
    params: dict | None = None,
    body: dict | None = None,
) -> tuple[int, dict]:
    response = requests.request(
        method,
        f"{LARAVEL_API_URL}{path}",
        params=params,
        json=body,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        timeout=REQUEST_TIMEOUT_SECONDS,
    )
    try:
        data = response.json()
    except ValueError:
        data = {"message": "The cart service returned an invalid response."}
    return response.status_code, data
