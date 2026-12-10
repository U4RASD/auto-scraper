---
name: blocks_and_limits
description: Anti-bot challenges (rate limits, CAPTCHAs, Cloudflare, fingerprinting, IP blocks) and how to detect and handle them
load_when:
  - HTTP 403 or 429 received
  - Page returned a challenge interstitial (Cloudflare, hCaptcha, Akamai, etc.)
  - Suspect bot detection, JA3/TLS fingerprinting, or IP-based block
  - Site requires session/cookie warmup before serving content
---

# Blocks and Limits

## www.npmjs.com returns 403 to sandbox IPs

npmjs.com serves HTTP 403 to the Docker sandbox's outbound IP even with a full set of Chrome-like headers (Sec-Fetch-*, Sec-Ch-Ua, Accept-Language, HTTP/2). Same request works from a normal residential IP. Don't waste cycles on more header tweaks — fall back to `registry.npmjs.org` JSON, which is unauthenticated and unblocked.
