# Evaluation Report — AI IT Support & Root Cause Analysis Agent

- **Generated At:** `2026-12-07T12:26:06.773430+00:00`
- **Execution Mode:** `Mock-Pipeline Measured (Deterministic Rules + MockLLMProvider / DeterministicMockEmbedder)`
- **Dataset:** `110` labeled logs (`33` dev / `77` test)
- **Labeling Method:** Human-authored synthetic SRE failure logs plus LogHub-inspired syslog/HDFS/Apache formats, assigned by deterministic ground-truth taxonomy.
- **Known Biases:** 1. Synthetic & LogHub-inspired examples contain cleaner error signatures than noisy multi-megabyte production logs. 2. Class distribution is balanced (10 per category), whereas production incidents are heavily skewed toward 4xx/5xx and transient network timeouts. 3. Edge cases like disk-space warnings or hardware errors test out-of-taxonomy fallback behavior.

## 1. Classification Results (Test Split, n=77) — Measured

| Metric | Value |
|---|---|
| Accuracy | 98.70% |
| Macro Precision | 98.86% |
| Macro Recall | 98.70% |
| Macro F1 | 98.69% |
| Latency (p50 / p95) | 0.27 ms / 1.04 ms |

### Per-Class Breakdown

| Category | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `auth_failure` | 7 | 100.00% | 100.00% | 100.00% |
| `config_error` | 7 | 100.00% | 100.00% | 100.00% |
| `database_connection` | 7 | 100.00% | 100.00% | 100.00% |
| `database_timeout` | 7 | 100.00% | 100.00% | 100.00% |
| `http_4xx` | 7 | 100.00% | 100.00% | 100.00% |
| `http_5xx` | 7 | 100.00% | 100.00% | 100.00% |
| `memory_cpu` | 7 | 87.50% | 100.00% | 93.33% |
| `network_timeout` | 7 | 100.00% | 100.00% | 100.00% |
| `python_runtime` | 7 | 100.00% | 100.00% | 100.00% |
| `server_unavailable` | 7 | 100.00% | 100.00% | 100.00% |
| `unknown` | 7 | 100.00% | 85.71% | 92.31% |

## 2. RAG Retrieval & Groundedness — Mock-Embedder Measured

| Metric | Value |
|---|---|
| Precision@3 | 68.33% |
| Recall@3 | 100.00% |
| MRR | 0.9500 |
| Citation Correctness | 50.00% |
| Evidence Keyword Support | 100.00% |
| Unanswerable Abstention Accuracy (n=5) | 100.00% |
| Hallucination Rate on Unanswerable | 0.00% |
| Retrieval + Answer Latency (p50 / p95) | 10.47 ms / 18.25 ms |

## 3. End-to-End 9-Node Workflow API Latency — Measured

- **Samples:** 10 | **Error Rate:** 0.00%
- **End-to-End Latency (p50 / p95):** 68.88 ms / 126.5 ms

## 4. Limitations

- Results generated under MockLLMProvider / DeterministicMockEmbedder measure deterministic rule/parser/pipeline behavior and retrieval wiring—NOT live Gemini reasoning quality.
- Log classification dataset (110 samples: 33 dev, 77 test) is balanced across 11 categories; production traffic is class-imbalanced.
- RAG corpus currently contains 3 curated runbooks; Recall@K and MRR will drop as corpus distractor density scales.
