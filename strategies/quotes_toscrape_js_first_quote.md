---
name: quotes_toscrape_js_first_quote
description: 'Extract the first quote (text, author, tags) from quotes.toscrape.com /js/ pages by parsing the embedded `var data = [...]` JSON array in the HTML source.'
site_type: js_rendered_with_embedded_json
goal: 'first quote: text, author, tags'
inputs:
  url: 'A quotes.toscrape.com /js/ or /js/page/N/ URL'
  goal: 'free-text goal (ignored)'
  hints: 'optional dict (ignored)'
outputs:
  status: "'ok' or 'error'"
  data: 'dict with text (str), author (str), tags (list[str])'
validated_on:
  - quotes.toscrape.com
confidence: 1.0
version: '1.0'
---

# quotes_toscrape_js_first_quote

The /js/ variant of quotes.toscrape.com renders client-side via `document.write`,
but the raw quotes live in the HTML as a literal `var data = [ ... ];` array.
We regex that out and `json.loads` it — no Playwright required.

## When to use
- URL under `quotes.toscrape.com/js/`
- Goal asks for a specific quote's text/author/tags
- You want the first quote (index 0). Trivially extendable to any index.

## Failure modes
- If the site changes the variable name or splits data across requests, the regex
  will miss and we return `{"status": "error", ...}`.
