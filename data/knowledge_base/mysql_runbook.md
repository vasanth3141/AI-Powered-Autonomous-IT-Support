# MySQL & PostgreSQL Connection Troubleshooting Runbook

## Symptoms and Error Codes
- `OperationalError: (2003, "Can't connect to MySQL server")` or `ECONNREFUSED` on port `3306` (MySQL) or `5432` (PostgreSQL).
- Application pods fail readiness checks after exhausting connection pool retries.

## Safe Diagnostic Steps (Read-Only)
1. Check database daemon status using `systemctl status mysql` or `pg_isready -h <host> -p 5432`.
2. Verify active listening ports with `ss -tlnp | grep -E '3306|5432'`.
3. Inspect recent database error logs for `max_connections` exhaustion or crash recovery messages.

## Remediation Guidelines
- Do NOT restart the primary database blindly during crash recovery; verify disk space (`df -h`) first.
- If `max_connections` is saturated, inspect idle connections via `SHOW PROCESSLIST` or `pg_stat_activity` before adjusting pool limits.
