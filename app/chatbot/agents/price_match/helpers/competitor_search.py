import os
import re
import time
import uuid
from urllib.parse import urlparse

import requests
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

# Retailers the store matches (keep in step with config/price_match.php in Laravel)
RETAILERS = {
    "amazon.com": "Amazon",
    "walmart.com": "Walmart",
    "target.com": "Target",
    "bestbuy.com": "Best Buy",
    "costco.com": "Costco",
    "samsclub.com": "Sam's Club",
    "apple.com": "Apple",
    "samsung.com": "Samsung",
    "newegg.com": "Newegg",
    "bhphotovideo.com": "B&H Photo",
    "gamestop.com": "GameStop",
    "macys.com": "Macy's",
    "kohls.com": "Kohl's",
    "nordstrom.com": "Nordstrom",
    "nike.com": "Nike",
    "ulta.com": "Ulta Beauty",
    "sephora.com": "Sephora",
    "kroger.com": "Kroger",
}

# Search, category and help pages list many items, so they are not one listing
NOT_A_LISTING = re.compile(r"/s\?|/s/|/b/|/search|/browse|/c/|/cp/|/shop/|/category|support\.|/help", re.I)
# Images that are site graphics, not product photos
NOT_A_PHOTO = re.compile(r"sprite|logo|icon|/nav|badge|banner|pixel|\.gif|\.svg", re.I)
PHOTO = re.compile(r"\.(jpe?g|png|webp)", re.I)
PRICE = re.compile(r"\$\s?\d[\d,]*(?:\.\d{2})?")

# Listings found in this process, so the price match uses the real listing instead of text the model wrote
LISTING_TTL_SECONDS = 30 * 60
_listings: dict[str, dict] = {}


# Return the retailer name for an accepted website, or None
def retailer_name(url: str) -> str | None:
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    for domain, name in RETAILERS.items():
        if host == domain or host.endswith(f".{domain}"):
            return name
    return None


# Search accepted retailers for a product and return up to max_results single listings with photo and text
def search_listings(product_name: str, brand: str | None = None, max_results: int = 3) -> list[dict]:
    client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    query = product_name if not brand or brand.lower() in product_name.lower() else f"{brand} {product_name}"
    query = f"{query} price"

    results = client.search(query=query, max_results=8, country="united states",
                            include_domains=list(RETAILERS)).get("results", [])
    # Searches limited to sites sometimes come back empty: search the whole web and keep accepted retailers
    if not any(is_listing(result["url"]) for result in results):
        results = client.search(query=query, max_results=10, country="united states").get("results", [])

    # Read a few extra pages, because some listings show no price
    candidates = [result for result in results if is_listing(result["url"])][:max_results + 2]
    if not candidates:
        return []

    pages = {page["url"]: page for page in client.extract(
        urls=[candidate["url"] for candidate in candidates], include_images=True).get("results", [])}

    listings = []
    for candidate in candidates:
        page = pages.get(candidate["url"], {})
        text = f'{candidate["title"]}\n{candidate.get("content", "")}\n{page.get("raw_content") or ""}'
        listing = {
            "listing_id": uuid.uuid4().hex[:8],
            "retailer": retailer_name(candidate["url"]),
            "retailer_url": candidate["url"],
            "title": clean_title(candidate["title"])[:255],
            "image_url": first_photo(page.get("images") or []) or preview_image(candidate["url"]),
            # Prices on the page, nearest to the top first; the model picks the listing's own price
            "prices_on_page": list(dict.fromkeys(PRICE.findall(text)))[:8],
            # The full store title first, since the shown title keeps only the name
            "summary": re.sub(r"\s+", " ", f'{candidate["title"]}. {candidate.get("content", "")}')[:600],
            "text": text,
        }
        # A listing without a price cannot be compared
        if listing["prices_on_page"]:
            listings.append(listing)
            remember(listing)

    return listings[:max_results]


# Drop the store's name from a page title, e.g. "Amazon.com: Apple iPad ..." or "... - Walmart.com"
def clean_title(title: str) -> str:
    title = re.sub(r"^[\w.&' -]+\.com\s*:\s*", "", title.strip())
    title = re.sub(r"\s*[-|:]\s*[\w.&' ]+\.com\s*$", "", title)
    names = "|".join(re.escape(name) for name in RETAILERS.values())
    title = re.sub(rf"\s*[-|:]\s*({names})\s*$", "", title, flags=re.I)
    title = title.split(" : ")[0].strip() or title
    # Keep the name before ": " (e.g. "Apple iPad (10th Generation): with A14 chip, ..."); the rest is detail
    return title.split(": ")[0].strip() or title


# Return a listing found earlier in this process, or None
def find_listing(listing_id: str) -> dict | None:
    listing = _listings.get(listing_id)
    return listing if listing and time.time() - listing["found_at"] < LISTING_TTL_SECONDS else None


# Check a page is a single listing on an accepted retailer
def is_listing(url: str) -> bool:
    return retailer_name(url) is not None and not NOT_A_LISTING.search(url)


# Return the first product photo on a page, or None
def first_photo(images: list) -> str | None:
    for image in images:
        url = image if isinstance(image, str) else (image or {}).get("url", "")
        if url.startswith("https://") and PHOTO.search(url) and not NOT_A_PHOTO.search(url):
            return url
    return None


# Return the page's preview image (og:image), or None; some retailers block this, which is fine
def preview_image(url: str) -> str | None:
    try:
        html = requests.get(url, timeout=5, headers={"User-Agent": "Mozilla/5.0"}).text
    except requests.RequestException:
        return None
    found = re.search(r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\']([^"\']+)', html)
    return found.group(1) if found and found.group(1).startswith("https://") else None


def remember(listing: dict) -> None:
    now = time.time()
    for key in [key for key, old in _listings.items() if now - old["found_at"] > LISTING_TTL_SECONDS]:
        del _listings[key]
    _listings[listing["listing_id"]] = {**listing, "found_at": now}
