# HTTP 5xx & Upstream Gateway Playbook

## 500 Internal Server Error vs 502/504 Gateway Errors
- **500 Internal Server Error:** Unhandled exception inside the application worker. Correlate the `request_id` between the API gateway and application logs.
- **502 Bad Gateway:** Upstream worker crashed, reset the TCP connection, or failed health checks.
- **504 Gateway Timeout:** Upstream request exceeded the proxy read timeout (commonly 15s–60s).

## Diagnostic Checklist
1. Check upstream `/api/v1/health` and `/readyz` endpoints.
2. Compare proxy error timestamps against application deployment rollouts and memory usage.
3. Verify DNS resolution and connection pool saturation on downstream services.
