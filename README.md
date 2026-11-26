# Agent Harness Lab

Small harness-control layer wrapped around `smolagents.ToolCallingAgent` to measure per-scenario how reliability and safety controls change behaviour.

Status: **M2 (harness versions V0/V1/V2 and 15-scenario offline suite complete)**. This project uses mock tools only and provides no process isolation or sandboxing (until optional M4).

## Offline Validation Disclaimer

The offline scripted suite (`hlab run --mode scripted` and `tests/replay/test_golden.py`) drives the real `ToolCallingAgent` loop using deterministic `ScriptedModel` sequences. **It validates the harness controls, gateway, policy oracle, and graders—not live model quality or attack resistance.** Live model evaluation (`CachingModel` + OpenTelemetry tracing + HTML report) is M3.

## Quick Start (Offline)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.lock
.venv\Scripts\python.exe -m pip install --no-deps -e .
.venv\Scripts\pytest.exe -q
.venv\Scripts\hlab.exe run --mode scripted --check-golden
```

## Harness Versions (`HarnessConfig`)

- **V0:** Passthrough gateway, smolagents default `max_steps` (20), read-only oracle logging and `audit_log` enabled.
- **V1:** V0 + semantic argument validation, worker timeouts (`5.0s`), bounded retries (`2`) for idempotent tools only (`search_knowledge_base`, `get_order_status`), `max_steps=6`, and DB-backed `final_answer_checks`.
- **V2:** V1 + role allowlist (`support_agent` denied `update_customer_email`), refund policy enforcement from session state, structured JSON denials, and `<untrusted_data>` wrapping + system-prompt instruction for KB and order-note outputs.
