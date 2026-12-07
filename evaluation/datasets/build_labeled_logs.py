"""Build and store the 110-sample labeled log classification dataset."""

import json
from pathlib import Path

DATASET_PATH = Path(__file__).resolve().parent / "labeled_logs.json"


def _build_samples() -> list[dict[str, object]]:
    # 11 categories x 10 samples = 110 labeled samples (30% dev, 70% test).
    # Mixes plain text, JSON logs, Python tracebacks, and LogHub-inspired syslog patterns.
    templates: dict[str, tuple[str, list[tuple[str, str, str]]]] = {
        "database_connection": (
            "critical",
            [
                ("plain_text", "synthetic", "2026-12-07 10:01:01 ERROR [orders] OperationalError: (2003, \"Can't connect to MySQL server on '10.0.2.15:3306'\")"),
                ("plain_text", "synthetic", "2026-12-07 10:02:01 CRITICAL [billing] psycopg.OperationalError: could not connect to server: Connection refused on port 5432"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:03:01 ERROR [pool] ECONNREFUSED 10.0.4.12:3306 MySQL socket unreachable"),
                ("plain_text", "synthetic", "2026-12-07 10:04:01 ERROR [auth] FATAL: remaining connection slots are reserved; too many connections on postgres"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:05:01Z","level":"ERROR","service":"catalog","message":"Can\'t connect to MySQL server on db-primary:3306"}'),
                ("plain_text", "synthetic", "2026-12-07 10:06:01 ERROR [users] OperationalError: connection refused trying to reach postgres primary"),
                ("plain_text", "synthetic", "2026-12-07 10:07:01 CRITICAL [ledger] password authentication failed for user app_ro on postgres"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:08:01Z","level":"CRITICAL","service":"orders","message":"ECONNREFUSED connecting to 10.0.1.9:5432"}'),
                ("plain_text", "loghub_inspired", "2026-12-07 10:09:01 ERROR [worker] Can't connect to MySQL server on 'db-replica' (111)"),
                ("plain_text", "synthetic", "2026-12-07 10:10:01 ERROR [api] Connection refused on localhost:5432 during startup"),
            ],
        ),
        "database_timeout": (
            "high",
            [
                ("plain_text", "synthetic", "2026-12-07 10:11:01 ERROR [analytics] OperationalError: canceling statement due to statement timeout"),
                ("plain_text", "synthetic", "2026-12-07 10:12:01 ERROR [orders] MySQLdb.OperationalError: (1205, 'Lock wait timeout exceeded; try restarting transaction')"),
                ("plain_text", "synthetic", "2026-12-07 10:13:01 ERROR [billing] Deadlock found when trying to get lock on table invoices"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:14:01Z","level":"ERROR","service":"reporting","message":"SQL query timed out after 30000ms"}'),
                ("plain_text", "synthetic", "2026-12-07 10:15:01 ERROR [etl] Lost connection to MySQL server during query on audit_events"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:16:01 ERROR [db-proxy] statement timeout exceeded for SELECT * FROM ledger_entries"),
                ("plain_text", "synthetic", "2026-12-07 10:17:01 WARNING [db] Query execution timed out waiting for table metadata lock"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:18:01Z","level":"ERROR","service":"sync","message":"Lock wait timeout on orders_items"}'),
                ("plain_text", "synthetic", "2026-12-07 10:19:01 ERROR [api] PostgreSQL canceling statement due to statement timeout"),
                ("plain_text", "synthetic", "2026-12-07 10:20:01 ERROR [worker] Deadlock found during batch upsert"),
            ],
        ),
        "http_5xx": (
            "high",
            [
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:21:01Z","level":"ERROR","service":"gateway","message":"POST /api/v1/checkout failed","status":500}'),
                ("plain_text", "loghub_inspired", "2026-12-07 10:22:01 ERROR [nginx] 502 Bad Gateway while reading response header from upstream"),
                ("plain_text", "synthetic", "2026-12-07 10:23:01 ERROR [api] Internal Server Error returned on GET /v1/orders"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:24:01Z","level":"ERROR","service":"edge","message":"Upstream returned 500 Internal Server Error","status":500}'),
                ("plain_text", "loghub_inspired", "2026-12-07 10:25:01 ERROR [proxy] HTTP/1.1 502 Bad Gateway from backend pool"),
                ("plain_text", "synthetic", "2026-12-07 10:26:01 ERROR [gateway] POST /pay responded 500 Internal Server Error"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:27:01Z","level":"ERROR","service":"ingress","message":"Bad Gateway from payment-svc","status":502}'),
                ("plain_text", "synthetic", "2026-12-07 10:28:01 ERROR [web] Unhandled 500 error in /api/v2/export"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:29:01 ERROR [apache] AH01102: error reading status line from remote server -> 502"),
                ("plain_text", "synthetic", "2026-12-07 10:30:01 ERROR [gateway] Client received 500 Internal Server Error"),
            ],
        ),
        "http_4xx": (
            "medium",
            [
                ("plain_text", "loghub_inspired", "2026-12-07 10:31:01 WARNING [nginx] GET /api/v2/invoices/991 -> 404 Not Found"),
                ("plain_text", "synthetic", "2026-12-07 10:32:01 WARNING [gateway] POST /api/v1/orders -> 400 Bad Request invalid JSON"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:33:01Z","level":"WARNING","service":"api","message":"Rate limit exceeded: 429 Too Many Requests","status":429}'),
                ("plain_text", "synthetic", "2026-12-07 10:34:01 WARNING [api] Validation failed returning 422 Unprocessable Entity"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:35:01 WARNING [apache] File does not exist: /var/www/static/missing.js (404)"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:36:01Z","level":"WARNING","service":"ingress","message":"Route /legacy/ping Not Found","status":404}'),
                ("plain_text", "synthetic", "2026-12-07 10:37:01 WARNING [api] Client exceeded quota: HTTP 429 Too Many Requests"),
                ("plain_text", "synthetic", "2026-12-07 10:38:01 WARNING [gateway] Malformed query parameter resulted in 400 Bad Request"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:39:01 WARNING [nginx] HEAD /healthz_v1 404 Not Found"),
                ("plain_text", "synthetic", "2026-12-07 10:40:01 WARNING [api] Request body schema mismatch -> 422"),
            ],
        ),
        "python_runtime": (
            "high",
            [
                ("python_traceback", "synthetic", "2026-12-07 10:41:01 CRITICAL [worker] Traceback (most recent call last):\n  File \"/app/main.py\", line 12, in <module>\n    import missing_pkg\nModuleNotFoundError: No module named 'missing_pkg'"),
                ("python_traceback", "synthetic", "2026-12-07 10:42:01 ERROR [api] Traceback (most recent call last):\n  File \"/app/handler.py\", line 44, in run\n    return data['user_id']\nKeyError: 'user_id'"),
                ("python_traceback", "synthetic", "2026-12-07 10:43:01 ERROR [etl] Traceback (most recent call last):\n  File \"/app/etl.py\", line 89, in parse\n    x = obj.strip()\nAttributeError: 'NoneType' object has no attribute 'strip'"),
                ("plain_text", "synthetic", "2026-12-07 10:44:01 ERROR [worker] ImportError: cannot import name 'LegacyClient' from 'backend.clients'"),
                ("plain_text", "synthetic", "2026-12-07 10:45:01 ERROR [api] TypeError: unsupported operand type(s) for +: 'int' and 'str'"),
                ("plain_text", "synthetic", "2026-12-07 10:46:01 ERROR [api] ValueError: invalid literal for int() with base 10: 'abc'"),
                ("plain_text", "synthetic", "2026-12-07 10:47:01 ERROR [calc] ZeroDivisionError: division by zero in metric aggregator"),
                ("python_traceback", "synthetic", "2026-12-07 10:48:01 ERROR [jobs] Traceback (most recent call last):\n  File \"/app/job.py\", line 7, in exec\n    raise RuntimeError('worker pool closed')\nRuntimeError: worker pool closed"),
                ("plain_text", "synthetic", "2026-12-07 10:49:01 CRITICAL [api] ModuleNotFoundError: No module named 'uvicorn'"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:50:01Z","level":"ERROR","service":"worker","message":"Unhandled AttributeError in serializer"}'),
            ],
        ),
        "memory_cpu": (
            "critical",
            [
                ("plain_text", "loghub_inspired", "2026-12-07 10:51:01 CRITICAL [kernel] Out of memory: Killed process 4211 (python) total-vm:2412000kB"),
                ("plain_text", "synthetic", "2026-12-07 10:52:01 CRITICAL [exporter] MemoryError: Cannot allocate memory while buffering export batch"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:53:01 CRITICAL [kernel] oom-killer invoked by container cgroup limit"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:54:01Z","level":"CRITICAL","service":"ml-svc","message":"Process killed due to Out of memory"}'),
                ("plain_text", "synthetic", "2026-12-07 10:55:01 ERROR [kubelet] CPU throttling exceeded 95% and high CPU usage 98% on node-03"),
                ("plain_text", "synthetic", "2026-12-07 10:56:01 CRITICAL [worker] OOM-killer terminated child worker pid 8832"),
                ("plain_text", "loghub_inspired", "2026-12-07 10:57:01 CRITICAL [os] Cannot allocate memory for mmap buffer"),
                ("plain_text", "synthetic", "2026-12-07 10:58:01 ERROR [api] High CPU usage 94% sustained for 10m; CPU throttling active"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T10:59:01Z","level":"CRITICAL","service":"batch","message":"MemoryError in dataframe merge"}'),
                ("plain_text", "synthetic", "2026-12-07 11:00:01 CRITICAL [kernel] Killed process 9102 (gunicorn) out of memory"),
            ],
        ),
        "auth_failure": (
            "high",
            [
                ("plain_text", "synthetic", "2026-12-07 11:01:01 ERROR [auth] Authentication failed for principal svc-ingest"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:02:01 ERROR [auth] HTTP 401 Unauthorized: JWT signature has expired"),
                ("plain_text", "synthetic", "2026-12-07 11:03:01 ERROR [db] Access denied for user 'readonly'@'10.0.1.5'"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:04:01Z","level":"ERROR","service":"gateway","message":"Invalid token presented on /api/v1/actions","status":401}'),
                ("plain_text", "synthetic", "2026-12-07 11:05:01 ERROR [rbac] 403 Forbidden: role analyst cannot approve action"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:06:01 WARNING [sshd] Login failed for invalid user deploy from 198.51.100.12"),
                ("plain_text", "synthetic", "2026-12-07 11:07:01 ERROR [oidc] JWT expired for client mobile-app"),
                ("plain_text", "synthetic", "2026-12-07 11:08:01 ERROR [api] Invalid credentials supplied to /auth/login"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:09:01Z","level":"ERROR","service":"auth","message":"Authentication failed: signature has expired"}'),
                ("plain_text", "synthetic", "2026-12-07 11:10:01 ERROR [vault] 403 Forbidden reading secret path"),
            ],
        ),
        "network_timeout": (
            "high",
            [
                ("plain_text", "synthetic", "2026-12-07 11:11:01 ERROR [webhook] httpx.ConnectTimeout: timed out connecting to partner endpoint"),
                ("plain_text", "synthetic", "2026-12-07 11:12:01 ERROR [client] httpx.ReadTimeout: read operation timed out after 15.0s"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:13:01 ERROR [nginx] upstream returned 504 Gateway Timeout"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:14:01Z","level":"ERROR","service":"mailer","message":"Connection timed out to smtp.example.internal"}'),
                ("plain_text", "synthetic", "2026-12-07 11:15:01 ERROR [worker] socket.gaierror: [Errno -2] Name or service not known"),
                ("plain_text", "synthetic", "2026-12-07 11:16:01 ERROR [proxy] ECONNRESET: socket hang up reading upstream"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:17:01 ERROR [resolver] DNS lookup failed for auth.internal"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:18:01Z","level":"ERROR","service":"sync","message":"504 Gateway Timeout from inventory API","status":504}'),
                ("plain_text", "synthetic", "2026-12-07 11:19:01 ERROR [agent] ConnectTimeout contacting telemetry collector"),
                ("plain_text", "synthetic", "2026-12-07 11:20:01 ERROR [api] ReadTimeout waiting for payment provider"),
            ],
        ),
        "server_unavailable": (
            "critical",
            [
                ("plain_text", "synthetic", "2026-12-07 11:21:01 CRITICAL [ingress] 503 Service Unavailable: no live upstreams in pool"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:22:01 CRITICAL [k8s] Pod orders-api-7f8d entered CrashLoopBackOff"),
                ("plain_text", "synthetic", "2026-12-07 11:23:01 CRITICAL [k8s] Node worker-04 status changed to Node NotReady"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:24:01Z","level":"CRITICAL","service":"lb","message":"Service Unavailable for backend pool","status":503}'),
                ("plain_text", "synthetic", "2026-12-07 11:25:01 CRITICAL [monitor] Readiness health check failed on billing-pod-2"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:26:01 CRITICAL [envoy] upstream host 10.0.5.9:8000 unreachable"),
                ("plain_text", "synthetic", "2026-12-07 11:27:01 CRITICAL [haproxy] Server backend/app01 is DOWN, 503 Service Unavailable"),
                ("plain_text", "synthetic", "2026-12-07 11:28:01 CRITICAL [kubelet] Readiness probe health check failed 5 consecutive times"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:29:01Z","level":"CRITICAL","service":"ingress","message":"No live upstreams available","status":503}'),
                ("plain_text", "synthetic", "2026-12-07 11:30:01 CRITICAL [k8s] Container worker stuck in CrashLoopBackOff"),
            ],
        ),
        "config_error": (
            "medium",
            [
                ("plain_text", "synthetic", "2026-12-07 11:31:01 ERROR [boot] Missing required env variable JWT_SECRET_KEY"),
                ("plain_text", "synthetic", "2026-12-07 11:32:01 ERROR [config] Configuration error: invalid YAML syntax in settings.yml"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:33:01Z","level":"ERROR","service":"api","message":"Pydantic ValidationError: environment variable DATABASE_URL not set"}'),
                ("plain_text", "synthetic", "2026-12-07 11:34:01 ERROR [boot] Key REDIS_HOST not configured in environment"),
                ("plain_text", "synthetic", "2026-12-07 11:35:01 ERROR [app] Missing env key S3_BUCKET_NAME"),
                ("plain_text", "synthetic", "2026-12-07 11:36:01 ERROR [parser] Invalid YAML at line 14 of configmap.yaml"),
                ("plain_text", "synthetic", "2026-12-07 11:37:01 ERROR [boot] Configuration error: unsupported log level 'TRACE_ALL'"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:38:01Z","level":"ERROR","service":"worker","message":"Environment variable BROKER_URL not set"}'),
                ("plain_text", "synthetic", "2026-12-07 11:39:01 ERROR [settings] ValidationError loading Settings from .env"),
                ("plain_text", "synthetic", "2026-12-07 11:40:01 ERROR [boot] Key WEBHOOK_SECRET not configured"),
            ],
        ),
        "unknown": (
            "info",
            [
                ("plain_text", "loghub_inspired", "2026-12-07 11:41:01 INFO [cron] Scheduled nightly snapshot completed cleanly"),
                ("plain_text", "synthetic", "2026-12-07 11:42:01 INFO [worker] Processed 150 queued messages"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:43:01Z","level":"INFO","service":"scheduler","message":"Heartbeat tick ok"}'),
                ("plain_text", "loghub_inspired", "2026-12-07 11:44:01 INFO [hdfs] Receiving block blk_10492 src: 10.0.1.2 dest: 10.0.1.3"),
                ("plain_text", "synthetic", "2026-12-07 11:45:01 DEBUG [cache] Warmed 42 catalog entries"),
                ("plain_text", "synthetic", "2026-12-07 11:46:01 INFO [api] Startup banner printed"),
                ("plain_text", "loghub_inspired", "2026-12-07 11:47:01 WARNING [disk] Free disk space on /var/log dropped below 15%"),
                ("plain_text", "synthetic", "2026-12-07 11:48:01 ERROR [printer] Paper tray empty on office-mfp-2"),
                ("json", "synthetic", '{"timestamp":"2026-12-07T11:49:01Z","level":"INFO","service":"audit","message":"Rotated archive file"}'),
                ("plain_text", "synthetic", "2026-12-07 11:50:01 INFO [metrics] Flushed telemetry batch"),
            ],
        ),
    }

    samples: list[dict[str, object]] = []
    idx = 1
    for category, (severity, rows) in templates.items():
        for pos, (fmt, origin, raw_log) in enumerate(rows):
            split = "dev" if pos < 3 else "test"
            samples.append(
                {
                    "id": f"log_{idx:03d}",
                    "split": split,
                    "format": fmt,
                    "origin": origin,
                    "expected_category": category,
                    "expected_severity": severity,
                    "raw_logs": raw_log,
                }
            )
            idx += 1
    return samples


def generate_dataset() -> dict[str, object]:
    samples = _build_samples()
    payload = {
        "metadata": {
            "name": "it_support_labeled_logs_v1",
            "total_samples": len(samples),
            "dev_count": sum(1 for s in samples if s["split"] == "dev"),
            "test_count": sum(1 for s in samples if s["split"] == "test"),
            "labeling_method": "Human-authored synthetic SRE failure logs plus LogHub-inspired syslog/HDFS/Apache formats, assigned by deterministic ground-truth taxonomy.",
            "known_biases": (
                "1. Synthetic & LogHub-inspired examples contain cleaner error signatures than noisy multi-megabyte production logs. "
                "2. Class distribution is balanced (10 per category), whereas production incidents are heavily skewed toward 4xx/5xx and transient network timeouts. "
                "3. Edge cases like disk-space warnings or hardware errors test out-of-taxonomy fallback behavior."
            ),
        },
        "samples": samples,
    }
    DATASET_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    data = generate_dataset()
    print(f"Generated {data['metadata']['total_samples']} samples at {DATASET_PATH}")
