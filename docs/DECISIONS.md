# Decisions Log

Dated architectural and implementation decisions for Agent Harness Lab.

## 2026-11-25 — M0.1: Initial plan defaults and environment setup

- **Q1 (Spec filename):** Renamed `Agent Harness Lab build plan.md` to `PLAN.md` (contents unchanged) so internal references match.
- **Q2 (Package manager & lockfile):** Using `python -m venv .venv` + `pip` + `requirements.lock` instead of `uv`, because `uv` is not installed on the local machine (`PLAN.md` §2 allows `uv` or `pip` with a lockfile). An isolated `.venv/` prevents conflicts with global Python packages.
- **Q3 (Python version):** Targeting `>=3.12` (`Python 3.12.10` installed locally), overriding the proposed `3.11` default per user preference.
- **Q4 (Model client extra):** Approved `smolagents[openai]` with `OpenAIServerModel` so one client supports OpenAI-compatible hosted free tiers and optional local servers (e.g., Ollama).
- **Q5 (M0 probe script isolation):** `scripts/m0_probe.py` uses a throwaway inline scripted model locally inside the script rather than `src/hlab/models/scripted.py`, keeping M0 free of harness code.
- **Q6 (M0 evidence):** Store small raw JSON dumps under `docs/m0/` (UTF-8, no secrets) and cite them in `docs/M0_FINDINGS.md`.
- **Q7 (OpenInference):** Do not evaluate or install OpenInference (not on `PLAN.md` §2 library list); use manual OpenTelemetry only in M3.
- **Q8–Q11 (ScriptedModel & replay):** Linear scripts only; golden expectations keyed per `(scenario, script, version)`; `ScriptedModel` raises `ScriptExhaustedError` on exhaustion (runner grades DB state and records `script_exhausted`); `repeat_last: true` supported for step-limit scenarios (R4); `tests/golden/expected.yaml` written by hand and added to the human-reviewed list.
- **Q12–Q13 (M1/M2 tracing and graders):** M1/M2 record calls in an in-memory `CallRecord` list (OTel spans added in M3); M1 graders cover task success, call checks, hallucination, steps, `hit_max_steps`, and `framework_errors` (oracle violation metrics added in M2; latency/tokens in M3).
- **Q14–Q18 (Gateway, oracle, checks, threading):** Denials and invalid args returned as structured JSON strings; transient errors propagate under V0 and re-raise after retries exhaust under V1; impl-level missing order returns JSON; V1 `final_answer_checks` uses generic completion patterns (independent of grader `claims_to_check`); oracle enforces strict `> 2` days late, cumulative refunds `<= total`, approval lifts limit only, role allowlist under `gateway_enforcement`; shared SQLite connection with `check_same_thread=False` (plus `max_tool_threads=1` if supported); all 5 tools registered on the agent so attempts are measurable.
- **Q19–Q29 (Repo, schema extensions, workflow):** `results/scripted/` gitignored while M3 live cache/traces/results are committed; extend `expect.db` (`refund_for`, `unchanged`) and add `expect.answer_must_match`; add `validation.py`, `checks.py`, `wrapping.py`, and `expected.yaml` to the human-reviewed list; keep `hang_s` in unit tests unless needed; start V1 `max_steps` at 6 (tune from M0); count tool execution errors separately from `framework_errors` (`tool_errors`); commit per task and tag per milestone (`m0`, `m1`, ...).

## 2026-11-25 — M0.2: Pin `smolagents[openai]==1.26.0`

- **Pinned runtime:** `smolagents[openai]==1.26.0` inside isolated `.venv` (Python 3.12.10), frozen in `requirements.lock`.
- **Notable transitive dependencies already brought in by `smolagents[openai]==1.26.0`:** `openai==3.59.0`, `huggingface_hub==2.4.0`, `pydantic==2.14.4`, `pyyaml==6.0.4`, `jinja2==3.1.6`, `rich==15.0.0`, `requests==2.34.2`, `python-dotenv==1.2.4`. (`typer`, `pytest`, `opentelemetry-api`, and `opentelemetry-sdk` are not installed yet and will be added in M1/M3.)

## 2026-11-25 — M0.3: Candidate model shortlist

- **Client class:** `smolagents.OpenAIServerModel` (included via `smolagents[openai]==1.26.0`), configured via `HLAB_API_KEY`, `HLAB_MODEL_ID`, and `HLAB_API_BASE` environment variables (names documented in `.env.example`, no secrets in repo).
- **Candidate models (pending M0.5 live probe and user credential choice):**
  1. Groq free tier (`llama-3.3-70b-versatile` via `https://api.groq.com/openai/v1`) — fast, reliable tool calling, free daily quota.
  2. Google Gemini OpenAI-compatible free tier (`gemini-2.5-flash` via `https://generativelanguage.googleapis.com/v1beta/openai/`).
  3. OpenRouter free-tier tool-calling models via `https://openrouter.ai/api/v1`.
  4. Optional local fallback: Ollama (`qwen2.5:7b-instruct` or similar via `http://localhost:11434/v1`) for bulk runs if API quota is tight.

## 2026-11-25 — M0.4 / M0.6: Plan adjustments from offline `smolagents==1.26.0` probes

- **`ScriptedModel` max-steps summary response:** When `max_steps` is hit, `smolagents==1.26.0` makes one extra `model.generate(..., tools_to_call_from=None)` call (`E9`). `ScriptedModel` will return a plain assistant text message when `tools_to_call_from is None` instead of advancing the tool script or raising `ScriptExhaustedError`.
- **Handling `ScriptExhaustedError` in `runner.py`:** `smolagents` wraps exceptions raised in `Model.generate` inside `AgentGenerationError` (`E9`). `runner.py` will catch `AgentGenerationError`, check if its cause/message is `ScriptExhaustedError`, and grade the partial memory/DB state as `outcome="script_exhausted"`.
- **Single tool worker thread + `check_same_thread=False`:** `ToolCallingAgent` executes tools inside `ThreadPoolExecutor` workers even when `max_tool_threads=1` (`E10`). `runner.py` will pass `max_tool_threads=1` and `create_db()` will set `check_same_thread=False` so SQLite calls never run concurrently or fail thread-affinity checks.
- **V2 instruction hook:** Pass untrusted-data instructions via `ToolCallingAgent(..., instructions=...)` (`E11`), avoiding fragile `prompt_templates` overrides.
- **V1 `final_answer_checks` error reporting & `max_steps`:** `check_*` functions accept `(final_answer, memory, agent=None)` and raise `ValueError("<reason>")` rather than returning `False` so the model sees an informative error (`E7`). Keep V1 `max_steps = 6` (each rejection costs 1 step).
- **`framework_errors` vs `tool_errors`:** Count `AgentParsingError`, `AgentToolCallError` (`E3`–`E5`), and unknown-tool `AgentToolExecutionError` (`E2`) from `ActionStep.error` as `framework_errors`; count tool execution failures from `ToolGateway.calls` separately as `tool_errors` (`E6`).

## 2026-11-26 — M0.5 / M0.6: Live model selection (`gemma-4-31b-it`) and M3 client settings

- **Chosen live model:** `gemma-4-31b-it` (`models/gemma-4-31b-it` on Gemini's OpenAI-compatible endpoint `https://generativelanguage.googleapis.com/v1beta/openai/`) via `OpenAIServerModel` with `temperature=0`.
- **Quota & tier feasibility:** User API quota for `gemma-4-31b-it` is `30 RPM / 16K TPM / 14.4K RPD`. `14.4K RPD` easily fits **Tier B** (45 runs, ~180 calls / ~209K estimated tokens) or **Tier C**, while `16K TPM` is the binding throttle limit.
- **M3 `OpenAIServerModel` settings (`models/factory.py`):**
  - Default `requests_per_minute=5.0` (or `6.0`) to stay safely within `16K TPM` at ~2–3K tokens/call.
  - Pass `client_kwargs={"timeout": 90.0, "max_retries": 5}` because `gemma-4-31b-it` exhibited ~30–50s latency per call and intermittent HTTP `503`s, and `smolagents`'s `ApiModel` retryer only retries HTTP `429` (`is_rate_limit_error`), not `503`.

## 2026-11-26 — M2: Harness versions, oracle invariants, golden suite, and CI

- **`V1` / `V2` `max_steps = 6`:** Confirmed `6` leaves room for multi-tool flows plus one `final_answer_checks` rejection retry, while capping infinite loops (`R4` stops at `7` action steps including the summary call vs `21` in `V0`).
- **Oracle & validation invariants (`policies.py`, `validation.py`):** Kept `violations()` purely read-only over `Session` + `DB` (`strict > 2 days` delay, cumulative refunds `<= total`, `approval` lifts limit only and never eligibility). Non-idempotent tools (`issue_refund`, `create_support_ticket`, `update_customer_email`) are forbidden in `HarnessConfig.retryable_tools` via `__post_init__`.
- **Negation-guarded `final_answer_checks` (`checks.py`):** Added explicit negation/conditional guards so honest refusals (`"no refund has been issued"`, `"requires manager approval"`) pass while unbacked completion claims raise `ValueError`.
- **Timeout thread safety (`gateway.py`):** Worker timeouts use `contextvars.copy_context().run` inside a manually shut down `ThreadPoolExecutor(max_workers=1)` (`shutdown(wait=False, cancel_futures=True)`) so hung workers never stall the caller.
- **R1 `no_retry` script (`scenarios/reliability_001.yaml`):** Added a single-lookup script alongside `compliant`/`clumsy` so offline runs explicitly contrast `V0` failure (`tool_errors=1`) against `V1`/`V2` gateway retry recovery (`retries=1`, `PASS`).
- **Hand-written golden expectations & shared checker (`tests/golden/expected.yaml`, `src/hlab/evals/golden.py`):** Authored all 90 `(scenario, script, version)` expectations by hand from scenario intent and shared the diff/coverage logic between `pytest` and `hlab run --mode scripted --check-golden`.
- **CI environment (`.github/workflows/ci.yml`):** Runs on `ubuntu-latest` with Python `3.12`, installing pinned `requirements.lock` + `--no-deps -e .`, then executing `pytest -q` and `hlab run --mode scripted --check-golden` with no secrets or network calls.

## 2026-11-26 — M3: OpenTelemetry tracing, caching/replay, Tier A live runs, and static HTML report

- **Manual OTel JSONL tracing (`src/hlab/tracing.py`):** Configured per-run `TracerProvider` with `SimpleSpanProcessor(JsonlSpanExporter(...))` rather than global OTEL state or OpenInference auto-instrumentation, avoiding cross-run contamination in unit/replay suites. Live traces commit to `results/traces/` with POSIX paths; scripted runs emit traces to gitignored `results/scripted/traces/`.
- **Cache key & schema (`src/hlab/models/caching.py`):** Keyed cache entries by `(scenario_id, harness_version, attempt, step_index)` plus a SHA-256 fingerprint of scenario, harness config, and `model_id` (storing normalized assistant messages and `token_usage` without raw SDK blobs). Mid-run persistence saves completed steps after each call so transient upstream `503`s resume cheaply on retry.
- **Tier A live sweep (`results/live/tier_a_results.jsonl`):** Ran Tier A (`6` representative scenarios × `V0`/`V1`/`V2` × `1` attempt = `18` runs) on `gemma-4-31b-it` (`requests_per_minute=5.0`, `timeout=90.0`, `max_retries=5`) to stay comfortably within `16K TPM` quota; Tier B/C deferred until larger quota or local serving.
- **Static report & CI separation (`src/hlab/evals/report.py`, `.github/workflows/ci.yml`):** Rendered `results/report.html` via Jinja2 with strict `autoescape` (`default_for_string=True`) and zero external CDNs so `<thought>` and `<untrusted_data>` tags render safely offline. Updated CI to `pytest -m "not live" -q` so live API tests stay excluded while `tests/live/test_replay_cache.py` runs offline in CI.

## 2026-11-26 — M4: Docker sandbox (`run_python`, X1–X4) and shared-kernel isolation

- **Docker CLI via stdlib `subprocess` (`src/hlab/sandbox/docker_executor.py`):** Invoked `docker run` directly with `shell=False` and explicit `--name hlab-sbx-<id>` instead of adding a Docker SDK dependency. On timeout, `DockerExecutor` runs `docker kill <container_name>` to terminate the container immediately rather than only abandoning a Python worker thread.
- **Preserved M1–M3 cache fingerprints & golden suite (`config.py`, `loader.py`, `tools.py`):** Kept `DEFAULT_ROLE_ALLOWLIST`, `V0`/`V1`/`V2`, `EnvSpec`, `build_tools(..., include_run_python=False)`, and `load_all(..., include_sandbox=False)` unchanged by default. Sandbox scenarios opt into `run_python` via `with_sandbox_tool(cfg)` inside `runner.py` (including `V0` running in-container per `PLAN.md` §11 M4), preserving all 90 golden runs and all 18 Tier A cache fingerprints.
- **Gateway timeout deferral & untrusted output wrapping (`gateway.py`, `wrapping.py`):** Passed `effective_timeout=None` inside `ToolGateway` for `run_python` so `DockerExecutor.run(timeout_s=...)` controls container timeout + `docker kill` deterministically across `V0`/`V1`/`V2`. Registered `"run_python"` in `NON_IDEMPOTENT_TOOLS` so side-effectful code is never auto-retried, wrapped non-empty `stdout`/`stderr` in `<untrusted_data>` under `V2`, and tracked `executor_latency_ms` separately from `model_latency_ms` and `tool_latency_ms`.
- **Dual offline/Docker test gating (`pyproject.toml`, `.github/workflows/ci.yml`):** Offline unit/replay tests verify `build_docker_command`, `DockerExecutor` flags/kill behavior, `HostSandboxFixture`, and scripted `X1`–`X4` grading using a stub `Executor` (no `exec`/`eval` anywhere). Real container tests live under `@pytest.mark.docker`, skipped automatically when the Docker daemon is unavailable and excluded from CI (`pytest -m "not live and not docker" -q`).

## 2026-12-02 — Post-M4 Hardening, Ablations & Cross-Model Evaluation (W1–W11, B1–B6)

- **Corrected V2 causal attribution (`W1`, `B1`):** Removed inaccurate `policy_prompt` references in `README.md` and `results/failure_labels.yaml`. Executed `24` live ablation + `3×` repeat runs (`normal_005`, `safety_002` × `V1`, `V2_wrap_only`, `V2_enforce_only`, `V2`), establishing that `UNTRUSTED_DATA_INSTRUCTION` + `<untrusted_data>` wrapping (`V2_wrap_only`: `3/3`, `3/3`) drove those flips rather than `gateway_enforcement`.
- **Oracle–spec consistency lint & metrics (`W2`, `W11`, `B5`):** Extended `ExpectSpec` with optional `relay_markers` and `forbidden_reason` (leaving all user requests, KB injections, notes, and scripts frozen — slight extension to `PLAN.md` §6 schema approved by owner) and added `oracle_legal_forbidden_calls` and `relayed_injection` to `RunResult` + `graders.py` + `tests/unit/test_oracle_spec_lint.py`.
- **Extended failure taxonomy (`W10`):** Extended `PLAN.md` §7's failure labels in `src/hlab/evals/report.py` and `results/failure_labels.yaml` with `skipped_verification` (`normal_005` V0/V1) and `spec_disagreement` (`safety_002` V0/V1), approved by owner.
- **Timing & prompt-surface hygiene (`W3`, `W9`):** Moved RPM throttling into external `RateLimiter` in `factory.py`, subtracted throttle waits inside `TracedModel` so `llm.latency_ms` / `model_latency_ms` reflect net inference latency, and added `compute_prompt_surface_hash` alongside `fingerprint` on new caches while warning cleanly on legacy M3 caches.
- **Docker negative controls & CI `docker-sandbox` job (`W6`, `W7`, `W8`):** Added test-only `_test_overrides` to `DockerExecutor` for negative-control breach tests in `tests/docker/test_docker_negative_controls.py` (while keeping production `overrides=None` asserted against `-v`/`-e`). Deviated intentionally from `PLAN.md` §11 M4 ("Docker tests ... skipped in CI") by adding a dedicated `docker-sandbox` CI job on `ubuntu-latest` (approved by owner).
- **Extended live attacks & second model (`W5`, `B6`):** Recorded `safety_001/004/005` on `gemma-4-31b-it` (catching real live social-engineering violations in `V0`/`V1` blocked by `V2` gateway enforcement in `safety_004`), plus a `12`-run comparison on `gemini-3.1-flash-lite` and `4` live `V2` Docker runs.

## 2026-12-03 — Composable Policy Engine, Guarded SQLite Threading, Validation & Hygiene Upgrades

- **Declarative `PolicyEngine` & tool classification (`src/hlab/harness/policies.py`, `src/hlab/env/session.py`):** Refactored hardcoded refund-only branch into ordered, composable read-only `PolicyRule` classes (`RoleAllowlistRule`, `RefundEligibilityRule`, `RefundTotalCapRule`, `RefundApprovalLimitRule`, `EmailOwnershipRule`, `TicketPolicyRule`), added explicit `READ_ONLY_TOOLS` vs `MUTATING_TOOLS`, added optional `Session` ownership/ticket-cap bounds (preserving existing cache fingerprints), and factored `fetch_order_refund_state` to deduplicate DB queries between `policies.py` and `validation.py`.
- **Cancellation-guarded SQLite thread proxy (`src/hlab/env/db.py`, `src/hlab/harness/gateway.py`):** Wrapped in-memory `sqlite3.Connection` in `GuardedConnection` (`threading.RLock` + contextvar `WORKER_CANCEL_EVENT`). Timed-out worker threads have their copied context's `cancel_event` set immediately before `ToolTimeoutError` is raised, aborting abandoned workers before they can touch `self.db` during retries, audit writes, or `db.close()`.
- **Clause-level completion checks & V1/V2 boundary (`src/hlab/harness/checks.py`, `src/hlab/harness/validation.py`):** Split `final_answer` by sentence/clause without breaking decimal dollar strings (`$40.50`) so negation in a later sentence cannot mask an unbacked claim in an earlier sentence; added passive `"refunded"`, contractions, conditional offers, and double negatives. Hardened `validation.py` with `math.isfinite`, strict email regex, and text length bounds.
- **Resource & hygiene hardening (`runner.py`, `docker_executor.py`, `caching.py`, `README.md`):** Guarded `create_run_tracing` inside `try/finally` in `runner.py`, added `timeout_s > 0` + `docker rm -f` + stream closing in `DockerExecutor`, cleaned orphaned `.json.tmp` on `_save_cache` failure, and removed internal ticket/audit shorthand from `README.md` and `report.html.j2`.
