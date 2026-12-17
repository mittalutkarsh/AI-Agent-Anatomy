# Runbook: checkout-api rollback

Service: **checkout-api**
Trigger: error rate > 5% for 5 minutes after a deploy.

1. Confirm deploy version in metrics (label `version`).
2. Compare canary vs stable replica error counts.
3. If deploy **v42** or newer shows 8× baseline 5xx, execute `rollback_to_v41`.
4. Page #checkout-oncall if rollback does not cut 5xx within 3 minutes.

Known: v42 shipped a timeout change (`PAYMENT_MS=200`); v41 used `PAYMENT_MS=800`.