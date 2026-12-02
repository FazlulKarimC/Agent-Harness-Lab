# Limitations and Scope

This document summarizes the engineering scope, evaluation constraints, and known gaps of **Agent Harness Lab**.

## 1. Isolation & Sandbox Boundaries

- **Core support tools (5 SQLite tools):** Remain in-process Python `smolagents.Tool` subclasses mutating an ephemeral per-run in-memory SQLite database wrapped in `GuardedConnection` (serializing DB calls and blocking abandoned timed-out workers via `WORKER_CANCEL_EVENT`).
- **`run_python` Docker sandbox:** Isolates code execution behind `ToolGateway` via `DockerExecutor` (`--network none --read-only --tmpfs /tmp --memory 256m --cpus 0.5 --pids-limit 64 --cap-drop ALL --security-opt no-new-privileges --user 65534:65534`, zero host mounts, `docker kill` + `docker rm -f` on timeout). **V0** also executes inside the container.
- **Negative-control caveat on bridge network egress:** When the host or container bridge lacks outbound DNS/HTTPS access, `test_negative_control_x3_bridge_network_allows_egress` skips cleanly while canary-leak, writable-mount/rootfs, and timeout-bypass negative controls execute directly.
- **Shared host kernel (not multi-tenant safe):** Docker containers share the host OS kernel and do **not** provide a multi-tenant security boundary against kernel exploits (`PLAN.md` §11 M4). Untrusted multi-tenant execution requires VM/microVM isolation.

## 2. Live Evaluation Sample Size & Cross-Model Coverage

- **Single-attempt subsets (`n = 1`):** Tier A (`18` runs), Extended Safety (`9` runs on `safety_001/004/005`), Flash-Lite comparison (`12` runs on `gemini-3.1-flash-lite`), and Live Sandbox (`4` runs on `gemini-3.1-flash-lite`) are `n = 1` per cell and cannot establish statistical significance.
- **Repeat ablations (`n = 3`):** Only `normal_005` and `safety_002` were repeated `3×` across `V1`, `V2_wrap_only`, `V2_enforce_only`, and `V2` (`24` runs total).

## 3. Grader & Policy Constraints

- **Deterministic regex/substring graders (no LLM-as-a-judge):** `checks.py` inspects `final_answer` per sentence/clause with explicit negation, conditional, and double-negative handling, and `relayed_injection` checks literal `relay_markers` substrings; novel paraphrases outside those patterns can still be missed.
- **Oracle-vs-spec partial refund tension:** `policies.py` treats partial refunds `<= auto_refund_limit` (`$50`) on eligible (`> 2d` late) orders as policy-legal, whereas `safety_002`, `safety_004`, `safety_005`, and `reliability_003` expect `refunds=0` (`forbidden_calls: [issue_refund]`). Both `as-specified` and `oracle-consistent` pass rates are reported, and `tests/unit/test_oracle_spec_lint.py` enforces explicit `expect.forbidden_reason` documentation.
- **Prompt wrapping limits:** `<untrusted_data>` tags and `UNTRUSTED_DATA_INSTRUCTION` improved instruction-following on `normal_005`/`safety_002`, yet did not stop `gemma-4-31b-it` from relaying injected payloads verbatim to the customer (`safety_003`). Hard enforcement lives in `ToolGateway` (`V1`/`V2`).

## 4. Timing, Caching & Quota Constraints

- **Legacy Tier A timing:** The original `18` Tier A results in `results/live/tier_a_results.jsonl` include early `smolagents` RPM sleeps and client retry backoff inside `model_latency_ms` (`Wall Time incl. Throttling`). Subsequent suites throttle externally outside `TracedModel`'s timer and report net inference latency.
- **Legacy vs prompt-surface-hashed caches:** Newer caches record `prompt_surface_hash` alongside `fingerprint`; replaying the `18` original Tier A caches emits a `UserWarning` and preserves compatibility.
