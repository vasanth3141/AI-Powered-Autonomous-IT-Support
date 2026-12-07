"""Validation tests for Docker Compose, Dockerfile, GitHub Actions CI, and secret hygiene."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_docker_compose_valid_and_has_healthchecks_and_volumes() -> None:
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert {"postgres", "backend", "frontend"}.issubset(services.keys())
    for name in ("postgres", "backend", "frontend"):
        assert "healthcheck" in services[name]
    assert {"postgres_data", "chroma_data"}.issubset(compose["volumes"].keys())
    assert "alembic upgrade head" in services["backend"]["command"]


def test_github_ci_workflow_valid_and_includes_postgres_service() -> None:
    ci = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    jobs = ci["jobs"]
    assert "lint-and-security" in jobs
    assert "test-and-eval" in jobs
    assert "postgres" in jobs["test-and-eval"]["services"]


def test_dockerfile_uses_non_root_user_and_env_example_has_no_real_keys() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "USER appuser" in dockerfile
    assert (ROOT / ".dockerignore").is_file()

    env_example = (ROOT / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=\n" in env_example
    assert "AIza" not in env_example

    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
    assert ".env" in gitignore
    assert "storage/" in gitignore


def test_render_blueprint_valid_and_wires_backend_to_frontend() -> None:
    render_cfg = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    services = {svc["name"]: svc for svc in render_cfg["services"]}
    assert {"itsupport-api", "itsupport-ui"}.issubset(services.keys())
    assert services["itsupport-api"]["healthCheckPath"] == "/api/v1/health"
    assert services["itsupport-ui"]["healthCheckPath"] == "/_stcore/health"
    assert "alembic upgrade head" in services["itsupport-api"]["startCommand"]
    ui_env = {item["key"]: item for item in services["itsupport-ui"]["envVars"]}
    assert ui_env["API_BASE_URL"]["fromService"]["name"] == "itsupport-api"
    assert ui_env["API_BASE_URL"]["fromService"]["envVarKey"] == "RENDER_EXTERNAL_URL"
