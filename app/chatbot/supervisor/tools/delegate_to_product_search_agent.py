from langchain.tools import tool

from app.chatbot.agents.product_search.run_product_search_agent import run_product_search_agent


@tool(response_format="content_and_artifact")
def delegate_to_product_search_agent(request: str) -> tuple[str, dict]:
    """Send a product search task to the Product Search Agent.

    Use it when the user wants to find, browse or compare products, e.g. by keyword,
    category, subcategory, brand, price range or type (top, featured, new arrival, best).
    The chosen products are shown to the user as cards below your answer.

    request -- The user's product request, rewritten as a clear standalone task.
    """
    search_result = run_product_search_agent(request)
    # Content goes to the supervisor, product IDs and categories to narrow stay in the artifact
    return search_result.message, {
        "product_ids": search_result.product_ids,
        "narrow_categories": search_result.narrow_categories,
    }
