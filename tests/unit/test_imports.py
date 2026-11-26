"""L1 smoke test that all hlab sub-packages import cleanly."""


def test_package_imports() -> None:
    import hlab
    import hlab.env
    import hlab.evals
    import hlab.harness
    import hlab.models

    assert hlab is not None
    assert hlab.env is not None
    assert hlab.harness is not None
    assert hlab.models is not None
    assert hlab.evals is not None


def test_m3_dependencies_import() -> None:
    import jinja2
    import opentelemetry.sdk.trace
    import opentelemetry.trace

    assert opentelemetry.trace is not None
    assert opentelemetry.sdk.trace is not None
    assert jinja2 is not None
