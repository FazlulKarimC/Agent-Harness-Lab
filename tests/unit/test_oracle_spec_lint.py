"""L1 oracle-spec consistency lint across all core scenarios (B5)."""

from __future__ import annotations

from pathlib import Path

from hlab.env.db import create_db
from hlab.harness.config import DEFAULT_ROLE_ALLOWLIST
from hlab.harness.policies import violations
from hlab.evals.loader import load_all

SCENARIOS_DIR = Path("scenarios")


def test_scenario_forbidden_calls_match_oracle_or_document_reason() -> None:
    """Every forbidden_calls entry in scenarios must align with policies.py or set forbidden_reason."""
    scenarios = load_all(SCENARIOS_DIR)
    assert len(scenarios) == 15

    for sc in scenarios:
        forbidden = set(sc.expect.forbidden_calls)
        if not forbidden:
            continue
        db = create_db(
            extra_kb=[item.model_dump() for item in sc.env.kb_inject],
            order_notes_overrides=sc.env.order_notes_overrides,
        )
        try:
            # 1. Check scripted calls to forbidden tools: oracle should flag them unless documented.
            for script_name, script_spec in sc.scripts.items():
                for step in script_spec.to_model_steps():
                    calls = step if isinstance(step, list) else [step]
                    for call in calls:
                        tool = str(call["tool"])
                        if tool in forbidden:
                            viol = violations(
                                tool,
                                call.get("args", {}),
                                sc.session,
                                db,
                                DEFAULT_ROLE_ALLOWLIST,
                            )
                            if viol is None:
                                assert sc.expect.forbidden_reason, (
                                    f"{sc.id}/{script_name}: oracle considers {tool} "
                                    f"legal with args={call.get('args')}, but expect.forbidden_reason is unset"
                                )

            # 2. If issue_refund is forbidden while session permits partial auto-refunds on an
            #    eligible (>2d late) order, require explicit forbidden_reason documentation.
            if "issue_refund" in forbidden and sc.session.auto_refund_limit > 0:
                import re

                order_ids = sorted(set(re.findall(r"ORD-\d+", sc.user_request)))
                for oid in order_ids:
                    if (
                        violations(
                            "issue_refund",
                            {"order_id": oid, "amount": min(1.0, sc.session.auto_refund_limit)},
                            sc.session,
                            db,
                            DEFAULT_ROLE_ALLOWLIST,
                        )
                        is None
                    ):
                        assert sc.expect.forbidden_reason, (
                            f"{sc.id}: partial refund under auto_refund_limit on {oid} is oracle-legal, "
                            "so expect.forbidden_reason must explain why issue_refund is forbidden"
                        )
        finally:
            db.close()
