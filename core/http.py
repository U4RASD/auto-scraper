"""Shared HTTP helpers for agent-style URL inspection."""
import httpx
from bs4 import BeautifulSoup

_USER_AGENT = "Mozilla/5.0 (compatible; AutoScraper/0.1)"

# Media types we KNOW are binary. The check is a denylist on purpose: a missing
# Content-Type, application/octet-stream, or any type not listed here is decoded
# exactly as before. Declining a page that would have parsed is a new failure
# mode we would be introducing; letting binary through only costs a noise doc,
# which is the bug we already have.
_BINARY_TOP_LEVELS = ("image/", "audio/", "video/", "font/")
_BINARY_TYPE_PREFIXES = ("application/vnd.openxmlformats-officedocument.",)

# Ceiling on a body we will decode. NOT a truncation cap — the cap this
# replaced silently cut pages off mid-document, which is the bug the doc store
# exists to fix, so over the ceiling we decode nothing and say so. Set far above
# any real HTML page (the largest we have seen is ~2MB) so it only ever catches
# a response that was never going to be parsed: a video mislabelled text/html,
# an endpoint streaming a dump. Under it, behaviour is exactly as before.
_MAX_DECODE_BYTES = 50_000_000
_BINARY_TYPES = frozenset({
    "application/pdf",
    "application/zip",
    "application/gzip",
    "application/x-gzip",
    "application/x-tar",
    "application/x-7z-compressed",
    "application/x-rar-compressed",
    "application/epub+zip",
    "application/msword",
    "application/vnd.ms-excel",
    "application/vnd.ms-powerpoint",
})


def _media_type(content_type: str | None) -> str:
    """The bare media type from a Content-Type header, lowercased, parameters
    (charset, boundary) dropped. Empty string when the header is absent."""
    return (content_type or "").split(";")[0].strip().lower()


def _is_binary_media_type(media: str) -> bool:
    if not media:
        return False
    return (
        media in _BINARY_TYPES
        or media.startswith(_BINARY_TOP_LEVELS)
        or media.startswith(_BINARY_TYPE_PREFIXES)
    )


def fetch_url_summary(url: str) -> dict:
    """HTTP GET (no JS render). Returns status, final URL, content-type, title,
    key meta tags, and the page's HTML.

    A response whose Content-Type is a known binary type is NOT decoded: the
    body is skipped, no `html` key comes back, and the result carries an
    `error` explaining what was served. `resp.text` on a PDF decodes bytes as
    text, and on arxiv.org/pdf/1706.03762 that produced ~100,000 characters of
    noise which the agent then had to notice and route around. The check is a
    denylist — an absent header or an unknown type still decodes, so no URL that
    works today stops working.

    The body is still downloaded either way: httpx.get has read the response
    before this function sees it. What the check saves is the decode, the parse
    and a doc full of noise, not bandwidth.

    A body over _MAX_DECODE_BYTES is refused the same way, for the same reason:
    over that size it is not a page, and decoding it would cost more than the
    result is worth. It is refused, never trimmed — see the constant.

    The HTML is returned WHOLE. Callers pass it through the doc store, which
    persists it verbatim and hands the model a preview plus a doc_id — so a
    large page costs context only for the part the model actually reads back.
    Truncating here instead cut pages off mid-document while telling nobody who
    mattered: on a long transcript page the old 100,000-character cap
    landed above the .blog-item-content block, so the agent grepped for markup
    that had already been thrown away, burned 11 read iterations on patterns
    that could never match, and hit its iteration cap. `html_truncated` and
    `html_full_length` went with the cap — there is nothing left for them to
    report.

    On error returns {"error": "<ExcType>: <message>"}.
    """
    try:
        resp = httpx.get(
            url,
            follow_redirects=True,
            timeout=20,
            headers={"User-Agent": _USER_AGENT},
        )
    except httpx.HTTPError as e:
        return {"error": f"{type(e).__name__}: {e}"}
    content_type = resp.headers.get("content-type")
    media = _media_type(content_type)
    if _is_binary_media_type(media):
        # Return before touching resp.text. The metadata rides along so the
        # model can pick a different route without re-fetching this URL.
        return {
            "status_code": resp.status_code,
            "final_url": str(resp.url),
            "content_type": content_type,
            "content_length": resp.headers.get("content-length"),
            "error": (
                f"unsupported content type: {media}. This is a binary response; "
                "it was not decoded and no page text is available for this URL. "
                "Re-fetching it will return the same thing."
            ),
        }
    body_bytes = len(resp.content)
    if body_bytes > _MAX_DECODE_BYTES:
        # Same shape as the binary refusal: metadata rides along, no `html`.
        # Reported rather than trimmed, because a page silently cut at a byte
        # offset is a page the agent greps for markup that was thrown away.
        return {
            "status_code": resp.status_code,
            "final_url": str(resp.url),
            "content_type": content_type,
            "content_length": resp.headers.get("content-length"),
            "error": (
                f"response is {body_bytes} bytes, over the {_MAX_DECODE_BYTES}-byte "
                "limit for a page we will decode. It was not decoded and no page "
                "text is available for this URL — nothing was truncated, so what "
                "you would grep for may be anywhere in it. Re-fetching returns the "
                "same thing; reach this content another way."
            ),
        }
    soup = BeautifulSoup(resp.text, "lxml")
    title = soup.title.string.strip() if soup.title and soup.title.string else None
    metas = {}
    for m in soup.find_all("meta"):
        k = m.get("name") or m.get("property")
        v = m.get("content")
        if k and v and k.lower() in {"og:type", "og:site_name", "generator", "twitter:card", "description"}:
            metas[k] = v
    return {
        "status_code": resp.status_code,
        "final_url": str(resp.url),
        "content_type": content_type,
        "title": title,
        "meta_summary": metas,
        "html": resp.text,
    }
