from dataclasses import dataclass, field

from langchain_core.messages import HumanMessage, ToolMessage

from app.chatbot.agents.inventory.inventory_agent import build_inventory_agent


# What the inventory agent returns: its answer and the products to show with their stock
@dataclass
class InventoryResult:
    message: str
    product_ids: list[int] = field(default_factory=list)


# Run a stock or restock question and collect the products the tools found
def run_inventory_agent(request: str) -> InventoryResult:
    messages = build_inventory_agent().invoke({"messages": [HumanMessage(content=request)]})["messages"]

    product_ids = []
    for message in messages:
        if isinstance(message, ToolMessage) and message.artifact:
            for product_id in message.artifact.get("product_ids", []):
                if product_id not in product_ids:
                    product_ids.append(product_id)

    return InventoryResult(message=messages[-1].content, product_ids=product_ids)
