# Describe an "add" that waits for the shopper's confirmation; Laravel shows it with Confirm and Cancel buttons
def pending_add(product_id: int, name: str, quantity: int, variants: dict | None) -> dict:
    options = f" ({', '.join(f'{k}: {v}' for k, v in variants.items())})" if variants else ""
    return {
        "type": "add",
        "product_id": product_id,
        "quantity": quantity,
        "variants": variants or {},
        "summary": f"add {quantity} {name}{options}",
    }


# Tell the model to stop and ask the shopper one question
def waiting_content(summary: str) -> str:
    return (
        '{"waiting_for_confirmation": "' + summary.replace('"', "'") + '", '
        '"next": "Nothing changed yet. Finish the other clear tasks of the request, then end by asking '
        'the shopper one short question to confirm this."}'
    )
