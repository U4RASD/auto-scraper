
import re, json
import httpx


def run(url: str, goal: str, hints: dict | None = None) -> dict:
    """Extract the first quote from quotes.toscrape.com/js/ style pages.

    The page renders quotes client-side via JS, but the raw data is embedded
    in the HTML source as `var data = [ ... ];`. We parse that JSON directly
    — no headless browser needed.
    """
    try:
        r = httpx.get(url, timeout=20.0, follow_redirects=True,
                      headers={"User-Agent": "Mozilla/5.0 (compatible; AutoScraper/1.0)"})
        r.raise_for_status()
    except Exception as e:
        return {"status": "error", "reason": f"fetch failed: {e}"}

    m = re.search(r"var\s+data\s*=\s*(\[.*?\]);", r.text, re.DOTALL)
    if not m:
        return {"status": "error", "reason": "embedded `var data` array not found"}

    try:
        data = json.loads(m.group(1))
    except Exception as e:
        return {"status": "error", "reason": f"json parse failed: {e}"}

    if not data:
        return {"status": "error", "reason": "quote data array is empty"}

    q = data[0]
    try:
        out = {
            "text": q["text"],
            "author": q["author"]["name"] if isinstance(q.get("author"), dict) else q.get("author"),
            "tags": list(q.get("tags", [])),
        }
    except Exception as e:
        return {"status": "error", "reason": f"unexpected schema: {e}"}

    return {"status": "ok", "data": out}
