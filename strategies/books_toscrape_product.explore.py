import httpx
from bs4 import BeautifulSoup
from urllib.parse import urljoin


def discover(seed_url: str, hints: dict | None = None) -> dict:
    """Discover additional product detail pages on books.toscrape.com by
    walking the catalog pagination and collecting links from product cards."""
    base = "http://books.toscrape.com"
    product_urls = set()
    pages_to_visit = [f"{base}/index.html"]
    visited = set()

    while pages_to_visit:
        page = pages_to_visit.pop(0)
        if page in visited:
            continue
        visited.add(page)

        try:
            r = httpx.get(
                page,
                timeout=20,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0 (compatible; AutoScraper/1.0)"},
            )
            r.raise_for_status()
        except Exception as e:
            if page == f"{base}/index.html":
                return {"status": "error", "reason": f"failed to fetch home page: {e}"}
            continue

        soup = BeautifulSoup(r.text, "lxml")

        for a in soup.select("article.product_pod h3 a"):
            href = a.get("href")
            if not href:
                continue
            abs_url = urljoin(page, href)
            if "/catalogue/" in abs_url and abs_url.endswith("/index.html"):
                if abs_url != seed_url:
                    product_urls.add(abs_url)

        next_a = soup.select_one("ul.pager li.next a")
        if next_a:
            next_href = next_a.get("href")
            if next_href:
                next_page = urljoin(page, next_href)
                if next_page not in visited:
                    pages_to_visit.append(next_page)

    if not product_urls:
        return {"status": "error", "reason": "no product detail URLs found"}

    urls = sorted(product_urls)
    return {
        "status": "ok",
        "urls": urls,
        "notes": f"discovered {len(urls)} product pages",
    }
