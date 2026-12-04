from dataclasses import dataclass


# Hold per-request data that tools need but the model must never see
@dataclass
class ChatContext:
    # Cart-only token Laravel creates for a logged-in shopper's message; None for guests
    cart_token: str | None = None
