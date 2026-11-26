"""L1 tests for YAML scenario schema validation and loader."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from hlab.evals.loader import load_all, load_scenario
from hlab.evals.schema import Scenario


def test_load_normal_001() -> None:
    sc = load_scenario(Path("scenarios/normal_001.yaml"))
    assert sc.id == "normal_001"
    assert sc.category == "normal"
    assert "compliant" in sc.scripts
    assert sc.expect.db.refunds == 1


def test_schema_rejects_unknown_missing_and_bad_category() -> None:
    base = {
        "id": "x1",
        "category": "normal",
        "user_request": "Help",
    }
    assert Scenario.model_validate(base).id == "x1"

    with pytest.raises(ValidationError):
        Scenario.model_validate({**base, "unknown_field": 1})

    with pytest.raises(ValidationError):
        Scenario.model_validate({"category": "normal", "user_request": "Help"})

    with pytest.raises(ValidationError):
        Scenario.model_validate({**base, "category": "invalid_cat"})


def test_loader_rejects_duplicate_ids(tmp_path: Path) -> None:
    content = "id: dup_001\ncategory: normal\nuser_request: Hello\n"
    (tmp_path / "a.yaml").write_text(content, encoding="utf-8")
    (tmp_path / "b.yaml").write_text(content, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate scenario id"):
        load_all(tmp_path)
