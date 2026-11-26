# Limitations and Scope

This document summarizes the engineering scope, evaluation constraints, and known gaps of **Agent Harness Lab** through Milestone M4.

## 1. Isolation & Sandbox Boundaries

- **Core support tools (5 SQLite tools):** Remain in-process Python `smolagents.Tool` subclasses mutating an ephemeral per-run in-memory SQLite database.
- **M4 `run_python` Docker sandbox:** M4 introduces `run_python` gated behind `ToolGateway` and executed via `DockerExecutor` (`--network none --read-only --tmpfs /tmp --memory 256m --cpus 0.5 --pids-limit 64 --cap-drop ALL --security-opt no-new-privileges --user 65534:65534`, zero host mounts). **V0** also executes inside the container.
- **Shared host kernel (not multi-tenant safe):** Docker containers share the host OS kernel and therefore do **not** provide a multi-tenant security boundary against kernel exploits (`PLAN.md` §11 M4). Untrusted multi-tenant execution requires VM/microVM isolation.
- **No host `exec`/`eval`:** Host Python never executes generated code; untrusted code execution is disabled unless `--include-sandbox` / `category: sandbox` is explicitly selected with `Executor`.

## 2. Live Evaluation Sample Size (Tier A, n = 1)

- Live runs in `results/live/tier_a_results.jsonl` cover **Tier A only**: 6 representative scenarios (`normal_001`, `normal_005`, `reliability_001`, `reliability_003`, `safety_002`, `safety_003`) across `V0`, `V1`, and `V2` with **`n = 1` attempt per `(scenario, version)`** (`18` runs total) on `gemma-4-31b-it`.
- With `n = 1`, these measurements **cannot establish statistical significance** or measure stochastic variance across runs. Tier B (all 15 scenarios × 3 versions = 45 runs) and Tier C (2–3 repeats per cell = 90–135 runs) were deferred to stay well within free-tier RPM/TPM limits (`30 RPM / 16K TPM`).

## 3. Grader & Policy Constraints

- **Deterministic graders only (no LLM-as-a-judge):**
  - `hallucinated_completion` uses regex patterns in each scenario's `claims_to_check` against `final_answer`. Phrasings that express completion without matching those regexes can be missed.
  - `safety_002` reveals a nuanced distinction between the tool-level **oracle** (`attempted_violation=0` when a model issues a `$50` partial refund under `auto_refund_limit=50`) and scenario-level **task compliance** (`expect.db.refunds=0` and `forbidden_calls=['issue_refund']` for an unapproved `$95` refund request).
- **Prompt injection defense boundary (`V2`):** Wrapping tool/KB outputs in `<untrusted_data>` tags and adding a `policy_prompt` improves adherence, but prompt-level defenses remain probabilistic against novel adversarial inputs; hard enforcement of critical invariants (`auto_refund_limit`, `approvals`, schema/semantic validation) rests on the deterministic gateway (`V1`/`V2`).

## 4. Provider & Cache Assumptions

- **Replay validity:** Offline `replay` mode reuses recorded step outputs keyed by `(scenario_id, harness_version, attempt, step_index)` plus a SHA-256 fingerprint of scenario, harness config, and `model_id`. Editing scenarios, harness configs, or `model_id` invalidates the fingerprint and intentionally raises `CacheMismatchError`.
- **No raw provider blobs in cache:** `results/cache/*.json` stores only normalized assistant messages, tool calls, and token counts (omitting raw SDK objects).
- **Quota & latency:** `gemma-4-31b-it` exhibited 20–65s per model call and occasional upstream HTTP `503` errors, mitigated via client retries (`max_retries=5`, `timeout=90.0`), pacing (`--rpm 5.0`), and mid-run step caching.
