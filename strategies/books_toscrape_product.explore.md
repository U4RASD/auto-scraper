---
confidence: 0.85
description: Discover product detail pages on books.toscrape.com by walking catalog
  pagination and extracting links from product cards.
method: pagination_link_walking
name: books_toscrape_product.explore
site_type: static_html_catalog
target_page_type: book product detail page
validated_on:
- books.toscrape.com
version: '1.0'
---

# books_toscrape_product.explore

Walks the `/catalogue/page-N.html` pagination (starting from the home page) and
extracts absolute URLs from `article.product_pod h3 a` links.

## Details
- Walks all catalog pages until there is no next link.
- Excludes the `seed_url` from the returned list.
- No JavaScript rendering required.