---
confidence: 0.95
description: Extract title, price, and availability text from a books.toscrape.com
  product detail page using static HTML parsing.
goal: book product title/price/availability
inputs:
  goal: freeform goal string (unused)
  hints: optional dict (unused)
  url: Product detail URL on books.toscrape.com (e.g. /catalogue/<slug>_<id>/index.html)
name: books_toscrape_product
outputs:
  data:
    availability: string (whitespace-collapsed, e.g. In stock (22 available))
    price: string (price with currency symbol, e.g. £51.77)
    title: string (book title as shown in h1)
  status: '"ok" or "error"'
site_type: static_html_catalog
validated_on:
- books.toscrape.com
version: '1.0'
---

# books_toscrape_product

Plain-HTML scraper for the Books to Scrape sandbox site. No JS rendering required.

## Selectors
- Title: `div.product_main h1`
- Price: `p.price_color`
- Availability: `p.instock.availability` (text includes an `<i>` icon and extra whitespace — collapse with `" ".join(text.split())`)

## Notes
- Static site, no anti-bot, no rate limiting observed.
- Works with plain `httpx.get` and default headers.