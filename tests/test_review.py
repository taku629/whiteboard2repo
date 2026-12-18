"""Verify the anonymous recorded flow through the FastAPI entry points."""

from hashlib import sha256
from io import BytesIO
from zipfile import ZipFile

from fastapi.testclient import TestClient

from app import main

client = TestClient(main.app)


def test_public_recorded_flow_without_model_or_writes(monkeypatch, tmp_path):
    monkeypatch.delenv("W2R_ALLOW_PRIVATE_LIVE", raising=False)
    monkeypatch.setattr(main, "JOBS", tmp_path / "unused")
    def unexpected(*args, **kwargs):
        raise AssertionError("the recording must not call the model or run generated tests")
    monkeypatch.setattr(main.vision, "read_board", unexpected)
    monkeypatch.setattr(main.agent, "run", unexpected)
    for path in ("/", "/review"):
        response = client.get(path)
        assert response.status_code == 200
        assert "記録デモ" in response.text
        assert "show-diff" in response.text
        assert "/static/review.js" in response.text
    for path in ("/static/review.js", "/samples/paper_rooms_v1.jpg", "/samples/paper_rooms_v2.jpg"):
        assert client.get(path).status_code == 200
    trace = client.get("/api/review/room-booking")
    assert trace.status_code == 200
    data = trace.json()
    assert data["mode"] == "recorded"
    assert any(part["id"] == "booking_api" for part in data["before"]["components"])
    assert all(part["id"] != "payments_api" for part in data["before"]["components"])
    assert any(part["id"] == "payments_api" for part in data["after"]["components"])
    assert any("3 active bookings" in item for item in data["summary"])
    assert "payments_api" in data["diff_mermaid"]
    bundle = client.get("/api/review/room-booking/download")
    assert bundle.status_code == 200
    assert bundle.headers["content-type"] == "application/zip"
    assert 'attachment; filename="whiteboard2repo-recorded-source.zip"' in bundle.headers["content-disposition"]
    assert bundle.headers["x-content-type-options"] == "nosniff"
    with ZipFile(BytesIO(bundle.content)) as archive:
        assert archive.testzip() is None
        prefix = "whiteboard2repo-recorded-v2/"
        assert sha256(archive.read(prefix + "board.json")).hexdigest() == sha256(
            (main.REVIEW_GRAPHS / "room-v2.json").read_bytes()).hexdigest()
        assert any(path == prefix + "tests/test_invariants.py" for path in archive.namelist())
        assert not any(path.endswith(".jpg") for path in archive.namelist())
    assert not main.JOBS.exists()


def test_public_routes_cannot_run_live_jobs_or_access_saved_results(monkeypatch):
    monkeypatch.delenv("W2R_ALLOW_PRIVATE_LIVE", raising=False)
    assert client.get("/api/health").json()["mode"] == "recorded"
    assert client.get("/api/samples").status_code == 200
    for endpoint in ("/api/analyze", "/api/build/a1", "/api/resnap/a1", "/api/update/a1",
                     "/api/github/a1/pr"):
        assert client.post(endpoint).status_code == 403
    assert client.get("/api/file/a1", params={"path": "board.json"}).status_code == 403
    assert client.get("/api/download/a1").status_code == 403


def test_private_demo_shows_clear_provider_failure_and_no_job(monkeypatch, tmp_path):
    monkeypatch.setenv("W2R_ALLOW_PRIVATE_LIVE", "1")
    monkeypatch.setattr(main, "JOBS", tmp_path / "jobs")
    def unavailable(*args, **kwargs):
        raise main.llm.LLMError("upstream internal details")
    monkeypatch.setattr(main.vision, "read_board", unavailable)
    assert "Read the board" in client.get("/").text
    assert "記録デモ" in client.get("/review").text
    response = client.post("/api/analyze", data={"sample": "board_rooms"})
    assert response.status_code == 503
    assert "/review" in response.json()["detail"]
    assert "upstream" not in response.text
    assert not main.JOBS.exists()


def test_private_live_default_cannot_publish_to_github(monkeypatch, tmp_path):
    monkeypatch.setenv("W2R_ALLOW_PRIVATE_LIVE", "1")
    monkeypatch.delenv("W2R_ALLOW_PRIVATE_GITHUB", raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "offline-test-stub")
    monkeypatch.setenv("W2R_GITHUB_REPO", "example/fixture-only")
    (tmp_path / "abc").mkdir()
    monkeypatch.setattr(main, "JOBS", tmp_path)
    def unexpected(*args, **kwargs):
        raise AssertionError("publishing must be explicitly enabled")
    monkeypatch.setattr(main.github_pr, "open_pr", unexpected)
    assert client.post("/api/github/abc/pr", json={}).status_code == 403



def test_generated_pytest_environment_does_not_inherit_service_secrets(monkeypatch):
    for key in ("MUSE_API_KEY", "GITHUB_TOKEN", "BUS_URL", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(key, "fixture-only")
    env = main.agent._test_environment()
    assert not (set(env) & {"MUSE_API_KEY", "GITHUB_TOKEN", "BUS_URL", "AWS_SECRET_ACCESS_KEY"})
    assert env["DATABASE_URL"] == "sqlite://"
    assert env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] == "1"
