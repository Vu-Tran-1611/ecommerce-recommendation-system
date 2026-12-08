import json

from fastapi import APIRouter, HTTPException
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.chatbot.chat_context import ChatContext
from app.chatbot.supervisor.shopping_supervisor import build_shopping_supervisor
from app.chatbot.supervisor.helpers.collect_product_ids import (
    collect_cart_result,
    collect_narrow_categories,
    collect_price_match,
    collect_product_ids,
    collect_stock_product_ids,
)
from app.schemas.chat_schema import ChatRequest

router = APIRouter(prefix="/api", tags=["chatbot"])


# Turn stored history into LangChain messages
def to_messages(request: ChatRequest) -> list:
    messages = [
        HumanMessage(content=item.content) if item.role == "user" else AIMessage(content=item.content)
        for item in request.history
    ]
    messages.append(HumanMessage(content=request.message))
    return messages


# Return the supervisor's answer, or the last sub-agent answer when the supervisor left it empty
def final_answer(messages: list) -> str:
    answer = messages[-1].content
    if isinstance(answer, str) and answer.strip():
        return answer

    for message in reversed(messages):
        if isinstance(message, ToolMessage) and isinstance(message.content, str) and message.content.strip():
            return message.content
    return answer if isinstance(answer, str) else ""


@router.post("/chat")
def chat(request: ChatRequest | None = None, questions: str | None = None):
    # Older callers send only ?questions=..., without history
    if request is None:
        if not questions:
            raise HTTPException(status_code=422, detail="message is required")
        request = ChatRequest(message=questions)

    try:
        shopping_supervisor = build_shopping_supervisor()
        result = shopping_supervisor.invoke(
            {"messages": to_messages(request)},
            context=ChatContext(cart_token=request.cart_token),
        )
        response = {"response": final_answer(result["messages"])}

        # Add products only when the product search agent found some
        product_ids = collect_product_ids(result["messages"])
        if product_ids:
            response["products"] = product_ids

        # Add products whose cards show a stock line, when the inventory agent answered
        stock_product_ids = collect_stock_product_ids(result["messages"])
        if stock_product_ids:
            response["stock_product_ids"] = stock_product_ids

        # Add categories to narrow down when the request was too broad
        narrow_categories = collect_narrow_categories(result["messages"])
        if narrow_categories:
            response["narrow_categories"] = narrow_categories

        # Add what the cart manager did, so Laravel can show cart cards, confirm buttons or a login link
        cart = collect_cart_result(result["messages"])
        response.update({key: value for key, value in cart.items() if value})

        # Add the store's price-match decision, so Laravel can show both items side by side
        price_match = collect_price_match(result["messages"])
        response.update({key: value for key, value in price_match.items() if value})
        print("response:", json.dumps(response, indent=2))

        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
