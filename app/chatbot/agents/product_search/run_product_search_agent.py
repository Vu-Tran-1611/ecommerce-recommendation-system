from langchain_core.messages import HumanMessage

from app.chatbot.agents.product_search.helpers.narrow_categories import check_narrowing
from app.chatbot.agents.product_search.helpers.search_result import get_search_result
from app.chatbot.agents.product_search.product_search_agent import ProductSearchResult, build_product_search_agent


# Run a product search: the agent decides, then code checks its narrowing
def run_product_search_agent(request: str) -> ProductSearchResult:
    product_search_agent = build_product_search_agent()
    result = product_search_agent.invoke({"messages": [HumanMessage(content=request)]})
    return check_narrowing(request, get_search_result(result))
