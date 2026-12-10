import httpx
from bs4 import BeautifulSoup


def run(url: str, goal: str, hints: dict | None = None) -> dict:
    """Extract title, price, and availability from a books.toscrape.com product page."""
    try:
        r = httpx.get(url, timeout=20, follow_redirects=True, headers={
            "User-Agent": "Mozilla/5.0 (compatible; AutoScraper/1.0)"
        })
        r.raise_for_status()
    except Exception as e:
        return {"status": "error", "reason": f"fetch failed: {e}"}

    soup = BeautifulSoup(r.text, "lxml")
    main = soup.select_one("div.product_main") or soup
    title_el = main.find("h1")
    price_el = main.select_one("p.price_color")
    avail_el = main.select_one("p.instock.availability") or main.select_one("p.availability")

    if not (title_el and price_el and avail_el):
        return {"status": "error", "reason": "expected product elements not found"}

    return {
        "status": "ok",
        "data": {
            "title": title_el.get_text(strip=True),
            "price": price_el.get_text(strip=True),
            # Collapse whitespace: availability text has leading icon + whitespace
            "availability": " ".join(avail_el.get_text().split()),
        },
    }
