---
name: tools_and_techniques
description: HTTP libraries, headers, delays, pagination patterns, JS-rendering tricks — what has worked across sites
load_when:
  - Starting to write extraction code for a new site
  - Deciding between plain HTTP (httpx/requests) vs. headless browser (Playwright)
  - Site uses heavy JS, infinite scroll, or non-trivial pagination
  - Need to set realistic headers, cookies, or session behavior
---

# Tools and Techniques

## JS-rendered pages often have data inline

Before reaching for Playwright on a "JS-rendered" page, grep the raw HTML for `var data =`, `window.__INITIAL_STATE__`, `__NEXT_DATA__`, `application/ld+json`, or similar. Many SPA-ish pages embed the full dataset in a script tag and only use JS to render it. A regex + json.loads is 100x faster than a headless browser. Example: quotes.toscrape.com/js/ has `var data = [...]` with every quote.

## npm: registry JSON API as reliable fallback

When scraping www.npmjs.com package pages, the sandbox IP often gets HTTP 403 even with realistic browser headers. The public `https://registry.npmjs.org/<pkg>` JSON API returns full package metadata (name, description, license, versions, dist-tags, repository, homepage) without auth or bot checks. Always use it as a fallback — and often it's simpler to use directly. For scoped packages use `@scope/name` (URL-encode only if needed; registry accepts raw `@`). Description/license from the latest version entry (`data.versions[data["dist-tags"].latest]`) matches what the UI displays; license may be a string or `{type: "MIT"}`.
