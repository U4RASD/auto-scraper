import re
import httpx
from bs4 import BeautifulSoup


def _extract_from_html(html, url):
    soup = BeautifulSoup(html, "lxml")
    name = None
    m = re.search(r"/package/(@?[^/?#]+(?:/[^/?#]+)?)", url)
    if m:
        name = m.group(1)

    description = None
    meta = soup.find("meta", attrs={"name": "description"})
    if meta and meta.get("content"):
        desc = meta["content"]
        # npm meta description shape: "<real desc>. Latest version: X, last published: ..."
        desc = re.split(r"\.\s*Latest version", desc)[0].strip()
        if desc and not desc.endswith("."):
            desc += "."
        description = desc

    license_val = None
    for h3 in soup.find_all("h3"):
        if h3.get_text(strip=True).lower() == "license":
            p = h3.find_next(["p", "span", "div"])
            if p:
                license_val = p.get_text(strip=True)
                break

    return {"name": name, "license": license_val, "description": description}


def _extract_from_registry(pkg, ua):
    reg = f"https://registry.npmjs.org/{pkg}"
    r = httpx.get(
        reg,
        headers={"User-Agent": ua, "Accept": "application/json"},
        timeout=30,
        follow_redirects=True,
    )
    if r.status_code != 200:
        return None, f"registry HTTP {r.status_code}"
    data = r.json()
    latest = data.get("dist-tags", {}).get("latest")
    ver = data.get("versions", {}).get(latest, {}) if latest else {}
    name = data.get("name", pkg)
    desc = ver.get("description") or data.get("description")
    if desc and not desc.endswith("."):
        desc = desc + "."
    lic = ver.get("license") or data.get("license")
    if isinstance(lic, dict):
        lic = lic.get("type") or lic.get("name")
    return {"name": name, "license": lic, "description": desc}, None


def run(url: str, goal: str, hints: dict | None = None) -> dict:
    ua = (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
    headers = {
        "User-Agent": ua,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Upgrade-Insecure-Requests": "1",
    }

    m = re.search(r"/package/(@?[^/?#]+(?:/[^/?#]+)?)", url)
    if not m:
        return {"status": "error", "reason": "URL does not look like an npm package page"}
    pkg = m.group(1)

    # Try HTML first
    html = None
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=30, http2=True) as c:
            r = c.get(url)
            if r.status_code == 200 and r.text:
                html = r.text
    except Exception:
        html = None

    if html:
        data = _extract_from_html(html, url)
        if data.get("name") and data.get("license") and data.get("description"):
            return {"status": "ok", "data": data, "source": "html"}

    # Fallback to npm registry JSON API (no anti-bot)
    data, err = _extract_from_registry(pkg, ua)
    if data:
        return {"status": "ok", "data": data, "source": "registry"}
    return {"status": "error", "reason": err or "extraction failed"}
