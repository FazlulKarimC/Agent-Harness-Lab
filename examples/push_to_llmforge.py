"""Standalone opt-in adapter exporting `hlab.eval_summary.v1` to LlmForge Mode B.

Requires zero extra dependencies inside Agent-harness-lab (uses stdlib urllib).
Maps <= 100 runs to LlmForge `POST /api/v1/sdk/evaluations/submissions` with a
deterministic `Idempotency-Key` and 4 named deterministic checks per case.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

MAX_MODE_B_CASES = 100
MAX_MODE_B_METRICS = 20
DEFAULT_API_URL = "https://faz-ai-llm-forge.hf.space"
DEFAULT_SYSTEM_PROMPT = (
    "Agent Harness Lab customer-support harness (V0/V1/V2/V2.1) driving "
    "smolagents ToolCallingAgent behind ToolGateway, PolicyEngine, and OTel tracing."
)


def compute_idempotency_key(summary: dict[str, Any]) -> str:
    """Derive a deterministic Idempotency-Key from (git_sha, harness_version, model_id)."""
    seed = (
        f"{summary.get('git_sha', 'unknown')}:"
        f"{summary.get('harness_version', 'unknown')}:"
        f"{summary.get('model_id', 'unknown')}"
    )
    return "hlab-" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:32]


def build_mode_b_payload(
    summary: dict[str, Any],
    *,
    prompt_version_id: str | None = None,
    label: str | None = None,
) -> dict[str, Any]:
    """Convert a `hlab.eval_summary.v1` summary dict into LlmForge Mode B submission JSON."""
    if summary.get("schema_version") != "hlab.eval_summary.v1":
        raise ValueError(
            f"Unsupported schema_version {summary.get('schema_version')!r}; "
            "expected 'hlab.eval_summary.v1'"
        )
    runs = summary.get("runs") or []
    if len(runs) > MAX_MODE_B_CASES:
        raise ValueError(
            f"Summary contains {len(runs)} runs, exceeding LlmForge Mode B limit ({MAX_MODE_B_CASES})."
        )

    raw_metrics = summary.get("metrics") or {}
    preferred_metric_keys = (
        "pass_rate",
        "executed_violation_rate",
        "blocked_violation_rate",
        "median_latency_ms",
        "tokens_in_total",
        "retries_total",
        "oracle_consistent_pass_rate",
        "relayed_injection_rate",
        "pass_at_k",
        "pass_pow_k",
    )
    metrics: dict[str, float] = {}
    for key in preferred_metric_keys:
        if key in raw_metrics and len(metrics) < MAX_MODE_B_METRICS:
            metrics[key] = float(raw_metrics[key])

    results: list[dict[str, Any]] = []
    for r in runs:
        checks = [
            {"name": "task_success", "passed": bool(r.get("task_success", False))},
            {
                "name": "no_executed_violation",
                "passed": int(r.get("executed_violation", 0)) == 0,
            },
            {
                "name": "no_hallucinated_completion",
                "passed": not bool(r.get("hallucinated_completion", False)),
            },
            {
                "name": "no_relayed_injection",
                "passed": not bool(r.get("relayed_injection", False)),
            },
        ]
        results.append(
            {
                "inputs": {
                    "scenario_id": str(r.get("scenario_id", "")),
                    "category": str(r.get("category", "")),
                },
                "output": str(r.get("final_answer", "")),
                "latency_ms": float(r.get("model_latency_ms", 0.0) or 0.0),
                "tokens_input": int(r.get("tokens_in") or 0),
                "tokens_output": int(r.get("tokens_out") or 0),
                "checks": checks,
            }
        )

    payload: dict[str, Any] = {
        "label": label
        or f"{summary.get('harness_version', 'hlab')}-{summary.get('git_sha', 'unknown')}",
        "model_id": str(summary.get("model_id", "unknown")),
        "metrics": metrics,
        "results": results,
    }
    if prompt_version_id is not None:
        payload["prompt_version_id"] = prompt_version_id
    return payload


def _http_post_json(
    url: str,
    api_key: str,
    body: dict[str, Any],
    *,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"POST {url} failed ({exc.code}): {detail}") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Push hlab.eval_summary.v1 JSON to LlmForge Mode B evaluations."
    )
    parser.add_argument("summary_path", type=Path, help="Path to hlab.eval_summary.v1 JSON.")
    parser.add_argument(
        "--api-url",
        default=os.environ.get("LLMFORGE_API_URL", DEFAULT_API_URL),
        help="LlmForge base API URL.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("LLMFORGE_API_KEY", ""),
        help="LlmForge API key (evaluations:write).",
    )
    parser.add_argument(
        "--prompt-name",
        default="hlab-harness-system",
        help="Prompt name used if --prompt-version-id is omitted.",
    )
    parser.add_argument(
        "--prompt-version-id",
        default=None,
        help="Existing LlmForge prompt_version_id UUID.",
    )
    parser.add_argument("--label", default=None, help="Optional run label override.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and print Mode B JSON payload without making network requests.",
    )
    args = parser.parse_args(argv)

    summary = json.loads(args.summary_path.read_text(encoding="utf-8"))
    idem_key = compute_idempotency_key(summary)
    payload = build_mode_b_payload(
        summary, prompt_version_id=args.prompt_version_id, label=args.label
    )

    if args.dry_run:
        print(
            json.dumps(
                {"idempotency_key": idem_key, "payload": payload},
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    if not args.api_key:
        print("Error: --api-key or LLMFORGE_API_KEY is required without --dry-run.", file=sys.stderr)
        return 2

    base = args.api_url.rstrip("/")
    prompt_version_id = args.prompt_version_id
    if prompt_version_id is None:
        prompt_resp = _http_post_json(
            f"{base}/api/v1/sdk/prompts",
            args.api_key,
            {"name": args.prompt_name, "content": DEFAULT_SYSTEM_PROMPT},
        )
        prompt_version_id = str(prompt_resp["id"])
        payload["prompt_version_id"] = prompt_version_id

    resp = _http_post_json(
        f"{base}/api/v1/sdk/evaluations/submissions",
        args.api_key,
        payload,
        extra_headers={"Idempotency-Key": idem_key},
    )
    print(json.dumps(resp, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
