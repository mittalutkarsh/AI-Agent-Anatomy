# Log patterns — checkout-api

| Signature | Meaning |
|-----------|---------|
| `payment_timeout vendor=stripe ms=200` | Downstream payment call aborted at 200 ms |
| `HTTP 502 upstream=checkout-api` | Edge gateway saw upstream failures |
| `deploy complete version=v42` | Release manager finished push |

Baseline healthy: ~0.3% 5xx, payment_timeout rare.
Post v42: 6.1% 5xx, payment_timeout bursts every 10–20 s.