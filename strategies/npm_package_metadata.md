---
name: npm_package_metadata
description: 'Extract npm package name, license, and description from an npmjs.com package page. Tries HTML scrape first; falls back to registry.npmjs.org JSON API if blocked.'
site_type: js_rendered_with_registry_fallback
goal: 'npm package name, license, description'
inputs:
  url: 'https://www.npmjs.com/package/<name>'
outputs:
  name: string
  license: string
  description: string
validated_on:
  - www.npmjs.com
confidence: 0.95
version: '1.0'
---

# npm_package_metadata

Extracts `name`, `license`, and `description` for an npm package.

## Approach
1. Derive package slug from the URL path `/package/<name>` (supports scoped `@scope/name`).
2. Try a plain HTTP GET with realistic browser headers. If 200:
   - `description`: from `<meta name="description">`, trimmed before the `. Latest version` suffix npm appends.
   - `license`: sidebar `<h3>License</h3>` followed by `<p>...</p>`.
   - `name`: from URL.
3. If the HTML fetch is blocked (403 from sandboxed IPs is common) or fields are missing, fall back to `https://registry.npmjs.org/<pkg>`:
   - `name`: top-level `name`.
   - `description`: latest version's `description` (fallback to top-level).
   - `license`: latest version's `license` (may be string or `{type: ...}`).
   - Add trailing period to description to match the UI-displayed string.

## Notes
- The registry API is public, unauthenticated, and not rate-limited for light use — a reliable fallback when www.npmjs.com blocks the request.
- npm's meta description has the form: `<desc>. Latest version: X, last published: ...`. Split on `. Latest version` to recover the pure description.
