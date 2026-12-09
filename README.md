# AI Services for E-Commerce Platform

This repository contains two AI services integrated with a Laravel e-commerce platform:

1. Product Recommendation System
2. Agentic AI Shopping Assistant

Together, these services support personalized product discovery, LLM-powered product search, and RAG-based customer support.

---

## 1. Overview

This repository contains the AI/ML services used by the e-commerce web application. The Product Recommendation System provides content-based and behavior-based product suggestions, while the Agentic AI Shopping Assistant uses an LLM, tool-calling logic, and RAG to help users search for products and answer store-policy questions.

Both services are exposed through FastAPI endpoints and integrated into the Laravel e-commerce platform.

The live demo is available at: https://demo.fashion-shop.uk

---


## 2. Product Recommendation System

The recommendation system supports two main recommendation flows:

- **Content-Based Similar Product Retrieval**

  One model, `similar_products` (`models/similar_products`, `app/services/similar_products_service.py`):

  - Uses TF-IDF vectors (words and word pairs) for product text features.
  - Uses One-Hot Encoding for brand, category, subcategory, and gender, plus the standardized price.
  - Uses cosine similarity with a KNN-based recommender to retrieve similar products.
  - Supports similar-product recommendations across 200+ products.

- **User-Behavior-Based Recommendation**

  The system uses deep learning recommendation models trained on a 10K+ interaction dataset containing clicks, wishlists, carts, and ratings.

  - BERT4Rec: used for cart and purchase history to capture sequential user behavior.
  - ComiRec: used for wishlist and high-rating behavior to capture multiple user interests.
  - Two-Tower: used for click and search behavior to support fast candidate retrieval.

---

## 3. Recommendation Evaluation

The behavior-based recommenders were evaluated using top-k recommendation metrics:

- Recall@K
- NDCG@K
- Hit@10

These metrics were used to compare how well each model retrieved and ranked relevant products for different user-intent signals.

---

## 4. Agentic AI Shopping Assistant

The AI shopping assistant is a **multi-agent supervisor** system built with LangChain. A supervisor agent reads the user's question and delegates each task to the right sub-agent. Each sub-agent has its own tools.

```
User ─▶ POST /api/chat ─▶ Shopping Supervisor
                            ├─▶ Cart Manager Agent   ─▶ add_to_cart / ask_to_confirm / get_cart / remove_from_cart / update_quantity
                            │                           ─▶ Laravel /api/ai/cart (shopper's own token)
                            ├─▶ Inventory Agent      ─▶ check_availability / check_restock
                            │                           ─▶ Laravel /api/ai/products/availability, /api/ai/products/restock
                            ├─▶ Price Match Agent    ─▶ find_product / request_price_match / search_competitors
                            │                           ─▶ Tavily (retailer listings), Laravel /api/ai/price-match (store rules)
                            ├─▶ Product Search Agent ─▶ search_products ─▶ Laravel /api/ai/products/search
                            └─▶ Store Policy Agent   ─▶ retrieve_store_policies ─▶ Pinecone (policy PDF)
```

The supervisor also gets the last 10 messages of the conversation (sent by Laravel, which stores them in Redis). Sub-agents stay stateless: the supervisor rewrites follow-ups such as "which one is the cheapest?" into standalone tasks ("Casio watches, cheapest first").

- **Product Search Agent**

  Finds products through the Laravel product search API, with filters for keyword, category, brand, price, and product type.

  For a whole category with no details ("do you have clothes?", "cosmetics") it does not search: it returns `narrow_categories` and the website shows that category's subcategories as buttons. `helpers/narrow_categories.py` checks this in code: if the request names a subcategory ("hoodies"), that subcategory is searched directly instead.

- **Cart Manager Agent** (based on Blake's agent from the CMPSC 441 group project)

  Shows, adds to and removes from the logged-in shopper's cart through the Laravel cart API. Laravel creates a cart-only token for each chat message and deletes it after the answer; the token travels in a hidden `ChatContext` (`chat_context.py`), so the model never sees it. Guests are asked to log in.

  It asks for confirmation instead of changing the cart when the request was interpreted ("add the second one"), a product name only partly matched, several rows would be removed, or the cart would be emptied. The pending action goes back to Laravel, which shows Confirm/Cancel buttons and carries it out itself; a typed "yes" also works.

- **Inventory Agent** (based on Arjun's idea from the CMPSC 441 group project; his code is not used)

  Answers stock questions about a specific product: is it in stock, how many are left, is a quantity available ("do you have 10 Takis?"), its current price, and when it will be restocked. `check_availability` adds the next delivery by itself when the one matching product is out of stock or short, so the answer says when more arrives. Without a scheduled delivery it says none is scheduled, never a made-up date. A partial name with several matches makes it ask which product. The supervisor sends browsing a category ("do you have hoodies?") to the Product Search Agent instead. The products come back as `stock_product_ids`, and their chat cards show a stock line.

- **Price Match Agent** (based on Jessica's idea from the CMPSC 441 group project; her code is not used)

  Handles "it's cheaper at Amazon", "can you match this price?" and "can I get a discount?". It finds our product (`find_product`), searches the US retailers the store matches with Tavily and reads each listing's price, condition and photo with Tavily extract (`search_competitors`), picks the same model (new if possible), and sends that evidence to Laravel (`request_price_match`). **The agent never decides or calculates a discount**: Laravel's rules (`config/price_match.php`) do, e.g. a gap of at most 20%, new items only, accepted retailers only, once per product per 30 days. An approved price is saved to the shopper's account and applies automatically in the cart for 24 hours and one order. The price the agent sends must appear on the listing it found, so it cannot make one up. The answer gives the store's reason, and Laravel shows our item and the retailer's item side by side (no link to the retailer). Guests are asked to log in.

```
Price Match Agent
 ├─ find_product ─────────┬─ several matches → ask which one
 │                        ├─ out of stock / not found → answer
 │                        └─ one product → next step
 ├─ search_competitors ───┬─ no listing with a price → answer
 │                        └─ listings → pick the same model
 └─ request_price_match (Laravel decides)
          ├─ approved → saved price + side-by-side cards + Add to cart / Go to cart
          └─ refused (gap too big, used, not a matched retailer, already matched...) → reason
```

- **Store Policy Agent (Agentic RAG)**

  Answers policy questions from e-commerce policy documents stored in Pinecone, including shipping, returns, warranty, payment, FAQ, customer support, privacy policy, terms, and about-us. Answers come only from the retrieved context, which lowers the risk of hallucination.

### Chatbot folder structure

```
app/chatbot/
├── llm.py                          # Shared chat model
├── chat_context.py                 # Hidden per-request data for tools (the shopper's cart token)
├── utils/
│   ├── laravel_api.py              # Calls Laravel AI API with the service key, or the cart API with a token
│   └── formatting.py               # Formats prices and dates so the model copies them
├── supervisor/
│   ├── shopping_supervisor.py      # Routes tasks to sub-agents (SUB_AGENTS registry)
│   ├── helpers/
│   │   └── collect_product_ids.py  # Reads product IDs, categories to narrow and cart results from a run
│   └── tools/                      # One delegate tool per sub-agent: run it, format for the supervisor
│       ├── delegate_to_cart_manager_agent.py
│       ├── delegate_to_inventory_agent.py
│       ├── delegate_to_price_match_agent.py
│       ├── delegate_to_product_search_agent.py
│       └── delegate_to_store_policy_agent.py
└── agents/                         # One folder per agent
    ├── cart_manager/
    │   ├── cart_manager_agent.py       # Cart rules prompt, tool call limit
    │   ├── run_cart_manager_agent.py   # Invokes the agent with the token, collects cart rows and pending actions
    │   ├── helpers/
    │   │   ├── cart_api.py             # Calls the cart API, trims results for the model
    │   │   └── pending_action.py       # Describes a change waiting for confirmation
    │   └── tools/
    │       ├── add_to_cart.py
    │       ├── ask_to_confirm.py
    │       ├── get_cart.py
    │       ├── remove_from_cart.py
    │       └── update_quantity.py      # Sets an exact quantity ("make it 2")
    ├── inventory/
    │   ├── inventory_agent.py          # Stock rules prompt, tool call limit
    │   ├── run_inventory_agent.py      # Invokes the agent, collects the products it found
    │   ├── helpers/
    │   │   └── inventory_api.py        # Looks up products by id or name, builds tool results
    │   └── tools/
    │       ├── check_availability.py   # Stock, price, quantity check (+ restock when short)
    │       └── check_restock.py        # Next delivery date and quantity
    ├── price_match/
    │   ├── price_match_agent.py        # Price-match steps prompt, tool call limits (one store request)
    │   ├── run_price_match_agent.py    # Invokes the agent with the token, collects the store's decision
    │   ├── helpers/
    │   │   └── competitor_search.py    # Tavily search + extract: listing price text, condition, photo
    │   └── tools/
    │       ├── find_product.py         # Our product and price
    │       ├── request_price_match.py  # Sends the evidence to Laravel, which decides
    │       └── search_competitors.py   # Listings at the retailers the store matches
    ├── product_search/
    │   ├── product_search_agent.py     # Returns a message + product IDs (structured output)
    │   ├── run_product_search_agent.py # Invokes the agent, then checks its narrowing
    │   ├── helpers/
    │   │   ├── catalog_filters.py      # Live catalog names from Laravel, cached 10 min
    │   │   ├── narrow_categories.py    # Checks the agent's category narrowing in code
    │   │   └── search_result.py        # Structured result, or found products if stopped early
    │   └── tools/
    │       └── search_products.py
    └── store_policy/
        ├── store_policy_agent.py
        ├── run_store_policy_agent.py   # Invokes the agent, returns its answer
        ├── store_policy_ingestion.py   # Loads the policy PDF into Pinecone
        └── tools/
            └── retrieve_store_policies.py
```

Each agent owns its folder, and each tool sits in its own file named after the tool.

Load the policy PDF into Pinecone from the project root:

```bash
python -m app.chatbot.agents.store_policy.store_policy_ingestion
```

### Adding a new agent

1. Create `app/chatbot/agents/<name>/` with a `tools/` folder, one file per tool.
2. Add `<name>_agent.py` with a cached `build_<name>_agent()`, following the existing agents.
3. Add `run_<name>_agent.py` with `run_<name>_agent(request)`, which invokes the agent and returns its result. Keep any checks of the agent's output here.
4. Add `app/chatbot/supervisor/tools/delegate_to_<name>_agent.py`, which calls the run function and formats the result for the supervisor.
5. Register that tool in `SUB_AGENTS` in `shopping_supervisor.py`.

---

## 5. Tech Stack

- FastAPI + Uvicorn
- PyTorch
- scikit-learn
- LangChain (langchain, langchain-openai, langchain-pinecone, langchain-community)
- OpenAI GPT (gpt-5.4-mini)
- Pinecone (vector store for RAG)
- LangSmith (agent tracing and observability)
- pandas, numpy, joblib
- Python-dotenv

---

## 6. Dataset / Knowledge Base

- **Product catalog**: 200+ cleaned products with text and categorical features.
- **User interactions**: 10K+ interactions including clicks, wishlist additions, cart additions, and star ratings (R1–R5).
- **Policy knowledge base**: Store policy PDF covering shipping, returns, refunds, warranty, payment methods, order cancellation, privacy policy, terms, FAQ, and customer support — chunked and embedded into Pinecone.

---

## 7. API Endpoints

All endpoints are prefixed with `/api`.

- **POST /api/recommend**

  Content-based similar product retrieval.

  Request body:
  ```json
  {
    "product_id": 1,
    "model_name": "similar_products",
    "top_k": 10
  }
  ```
  - `model_name`: `similar_products`
  - `version`: not used; accepted for backward compatibility

  Response:
  ```json
  {
    "product_id": 1,
    "model_name": "similar_products",
    "recommendations": [12, 45, 78]
  }
  ```

- **POST /api/recommend/recent**

  Behavior-based recommendation from recent user interactions.

  Request body:
  ```json
  {
    "user_id": 42,
    "model_name": "bert4rec",
    "top_k": 10,
    "interactions": [
      {
        "product_id": 10,
        "category_id": 3,
        "interaction_type": "cart_add"
      }
    ]
  }
  ```
  - `model_name`: `bert4rec` | `comirec` | `twotower`
  - `interaction_type`: `click` | `wishlist_add` | `cart_add` | `R5` | `R4` | `R3` | `R2` | `R1`

  Response:
  ```json
  {
    "model_name": "bert4rec",
    "user_id": 42,
    "recommendations": [101, 202, 303]
  }
  ```

- **POST /api/chat**

  AI shopping assistant.

  JSON body: the new `message` and the recent `history` (oldest first). Assistant messages may end with a `[Shown products: ...]` note so follow-ups can refer to them.
  ```json
  {
    "message": "which one is the cheapest?",
    "history": [
      {"role": "user", "content": "Show me Casio watches"},
      {"role": "assistant", "content": "Here are some Casio watches.\n[Shown products: 1. Casio Junior Sports Kid Watch Red $25 (id 140); ...]"}
    ]
  }
  ```
  Laravel also sends `cart_token` for a logged-in shopper: a cart-only token made for this message. It is passed to the cart tools in a hidden context, never to the prompt or history.

  Older callers can still send only the query parameter `questions` (no history).

  Response:
  ```json
  {
    "response": "Here are some men's watches under $500.",
    "products": [136, 132, 133]
  }
  ```
  - `response`: plain text with simple Markdown, no HTML.
  - `narrow_categories`: catalog categories to narrow down with subcategory buttons. Only present for broad category requests, which return no products.
  - `products`: product IDs picked by the Product Search Agent, most relevant first. Laravel loads them and renders the product cards. Only present when products were found, so policy answers return `response` alone.
  - `cart_item_ids`: cart rows to show as cart cards (the whole cart, or the added/changed row).
  - `stock_product_ids`: products whose cards show a stock line. Only present when the Inventory Agent answered.
  - `pending_action`: a cart change waiting for the shopper, e.g. `{"type": "add", "product_id": 257, "quantity": 1, "variants": {}, "summary": "add 1 x Apple MacBook Air M2 Laptop"}` or `{"type": "remove", "items": [{"cart_item_id": 11, "quantity": null}], "summary": "..."}`.
  - `cart_changed`: true when the cart changed, so the website updates its cart count.
  - `login_required`: true when a guest asked for a cart task or a price match.
  - `cart_checked`: true when the Cart Manager Agent ran, even if the cart was empty, so Laravel knows the answer depends on the cart.
  - `price_match_id`: the store's saved price-match decision; Laravel shows our item and the retailer's side by side. Only present when the Price Match Agent asked the store.

---

## 8. Local Setup

1. Clone the repository.
2. Create and activate a Python environment.
   ```bash
   conda env create -f environment.yml
   conda activate <env-name>
   ```
   Or using pip:
   ```bash
   pip install -r requirements.txt
   ```
3. Configure environment variables (see section 10).
4. Start the FastAPI server.
   ```bash
   uvicorn app.main:app --reload
   ```
5. Make sure the Laravel e-commerce API is running.
6. Test recommendation and chatbot endpoints.

---

## 9. Environment Variables

Create a `.env` file at the project root with the following variables:

```env
OPENAI_API_KEY=your_openai_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=your_pinecone_index_name
LARAVEL_API_URL=http://your-laravel-app-url
AI_SERVICE_KEY=same_value_as_laravel_AI_SERVICE_KEY
LANGCHAIN_API_KEY=your_langsmith_api_key
TAVILY_API_KEY=your_tavily_api_key
```

`TAVILY_API_KEY` lets the Price Match Agent search other retailers.

`AI_SERVICE_KEY` must match `AI_SERVICE_KEY` in the Laravel `.env`. With it, Laravel's AI API allows 600 requests per minute (`AI_SERVICE_RATE_LIMIT`) for this service. Without it, the service shares the public limit of 60 per minute.

---

## 10. Where Models Are Applied in the Website

The following describes where each model applies on https://demo.fashion-shop.uk:

- **KNN (Hybrid: TF-IDF + Cosine Similarity)**: Visible on any product detail page. Scroll to the bottom of the page to find the "You May Also Like These Products" section, which shows content-based similar products.

  This is the `similar_products` model (`models/similar_products`: `knn_model.joblib`, `feature_matrix.joblib`, `metadata.joblib`). Retrain it after catalog changes:

  1. Export the products from the shop database to `data/raw_data/products.csv` (same columns, including `gender`).
  2. Run `python -m training.train_similar_products` from the project root. It cleans the data into `data/cleaned_data`, rebuilds the model in `models/similar_products`, and prints how many top-10 neighbours changed.
  3. Restart the server, since models are loaded at startup.

- **ComiRec**: Shown on the homepage or user feed as the "Continue Exploring Your Style" section. Driven by recent clicks and wishlist activity to capture multiple user interests.

- **Two-Tower Model**: Shown as the "Personalized Recommendations" section. Driven by clicks, wishlist additions, cart additions, and ratings to provide personalized suggestions.

- **BERT4Rec**: A sequence-aware model that considers the order of user interactions to predict what the user is likely to engage with next.

- **AI Shopping Assistant**: Accessible via the floating chat icon at the bottom-right corner of every page. Supports product search with filters and answers store-policy questions using RAG.

---

## 11. Screenshots / Demo

- Detailed explanations and screenshots showing each model’s results are available on my LinkedIn profile: https://www.linkedin.com/in/hoang-tran-963b8b416/

---

## 12. Future Improvements

- Add real-time model retraining pipeline triggered by new interaction data.
- Expand chatbot tools to support order tracking and account management.
- Introduce A/B testing framework to compare recommendation models in production.
- Add caching layer (e.g., Redis) for frequent recommendation requests.
- Improve cold-start handling for new users with no interaction history.
