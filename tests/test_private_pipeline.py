"""Full private pipeline test using only predetermined local fixtures, no model."""
import base64
from collections import deque
from io import BytesIO
import json
from zipfile import ZipFile

from fastapi.testclient import TestClient
from PIL import Image

from app import main

V1 = {
    "title": "Fixture Room Booking",
    "components": [{"id": "booking", "label": "Booking", "kind": "service"}],
    "edges": [], "questions": [],
    "notes": [{"text": "No double bookings", "invariant": "Reject an overlapping room booking"}],
}
V2 = {
    **V1,
    "components": [*V1["components"], {"id": "payments", "label": "Payments", "kind": "external"}],
    "edges": [{"from": "booking", "to": "payments", "label": "charge", "protocol": "http"}],
    "notes": [*V1["notes"], {"text": "Maximum three active bookings",
                           "invariant": "Reject a fourth active booking for one user"}],
}
BASE = """from fastapi import FastAPI
app = FastAPI()

@app.get('/health')
def health():
    return {'service': 'booking', 'status': 'ok'}

@app.get('/can-book')
def can_book(overlapping: bool = False, active: int = 0):
    return {'allowed': not overlapping}
"""
UPDATED = BASE.replace("not overlapping", "not overlapping and active < 3")
INITIAL_TEST = """from fastapi.testclient import TestClient
from services.booking.app import app
client = TestClient(app)

def test_no_overlap():
    assert client.get('/can-book', params={'overlapping': True}).json() == {'allowed': False}
"""
UPDATED_TEST = INITIAL_TEST + """

def test_fourth_is_rejected():
    assert client.get('/can-book', params={'active': 3}).json() == {'allowed': False}
"""


def tool(name, index, **payload):
    return {"id": str(index), "function": {"name": name, "arguments": json.dumps(payload)}}


def implementation(source, test):
    return {"tool_calls": [tool("write_file", 1, path="services/booking/app.py", content=source),
                           tool("write_file", 2, path="tests/test_invariants.py", content=test),
                           tool("run_tests", 3), tool("finish", 4, summary="Fixture complete")]}


def mutant(source, original, replacement):
    return {"content": f"```python\n{source.replace(original, replacement)}```\nMUTATION: Fixture mutation"}


def events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def test_keyless_private_pipeline_with_deterministic_mock(monkeypatch, tmp_path):
    monkeypatch.setenv("W2R_ALLOW_PRIVATE_LIVE", "1")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("W2R_GITHUB_REPO", raising=False)
    monkeypatch.setattr(main, "_builds", deque())
    monkeypatch.setattr(main, "JOBS", tmp_path / "jobs")
    expected = deque([
        ("vision", {"content": json.dumps(V1)}),
        ("tools", implementation(BASE, INITIAL_TEST)),
        ("mutation", mutant(BASE, "not overlapping", "True")),
        ("vision", {"content": json.dumps(V2)}),
        ("tools", implementation(UPDATED, UPDATED_TEST)),
        ("mutation", mutant(UPDATED, "active < 3", "True")),
    ])

    def fake_chat(messages, *, tools=None, **kwargs):
        kind, result = expected.popleft()
        if kind == "vision":
            delivered = messages[1]["content"][1]["image_url"]["url"]
            prefix, data = delivered.split(",", 1)
            assert prefix == "data:image/jpeg;base64"
            with Image.open(BytesIO(base64.b64decode(data))) as image:
                assert image.format == "JPEG" and image.width > 0
                image.verify()
        elif kind == "tools":
            assert tools and messages[0]["role"] == "system"
        else:
            assert tools is None and "Business rule under test" in messages[1]["content"]
        return result

    monkeypatch.setattr(main.llm, "chat", fake_chat)
    with TestClient(main.app) as client:
        analysis = client.post("/api/analyze", data={"sample": "paper_rooms_v1"})
        assert analysis.status_code == 200
        initial = analysis.json()
        assert initial["graph"]["components"][0]["id"] == "booking"
        job_id = initial["job_id"]
        result = events(client.post(f"/api/build/{job_id}", json={"graph": initial["graph"]}))
        assert result[0]["type"] == "scaffold"
        assert any(event["type"] == "tests" and event["ok"] for event in result)
        assert next(event for event in result if event["type"] == "proof")["results"][0]["caught"] is True
        assert result[-1]["tests_ok"] and result[-1]["counts"] == {"passed": 2}
        first = client.get(result[-1]["download"])
        with ZipFile(BytesIO(first.content)) as archive:
            assert archive.testzip() is None
            assert archive.read(f"whiteboard2repo-{job_id}/services/booking/app.py").decode() == BASE

        assert client.post(f"/api/update/{job_id}", json={}).status_code == 409
        resnap = client.post(f"/api/resnap/{job_id}", data={"sample": "paper_rooms_v2"})
        assert resnap.status_code == 200
        diff = resnap.json()
        assert diff["diff"]["count"] == 3
        assert diff["diff"]["components"]["added"][0]["id"] == "payments"
        result = events(client.post(f"/api/update/{job_id}", json={}))
        assert result[0]["type"] == "scaffold_diff"
        assert next(event for event in result if event["type"] == "proof")["results"][0]["caught"] is True
        assert result[-1]["version"] == 2 and result[-1]["can_pr"]
        assert result[-1]["tests_ok"] and result[-1]["counts"] == {"passed": 3}
        second = client.get(result[-1]["download"])
        with ZipFile(BytesIO(second.content)) as archive:
            assert archive.testzip() is None
            assert archive.read(f"whiteboard2repo-{job_id}/services/booking/app.py").decode() == UPDATED
            assert not any("/.git/" in path for path in archive.namelist())

        preview = client.post(f"/api/github/{job_id}/pr", json={"repo": "example/fixture-only"})
        assert preview.status_code == 200 and preview.json()["preview"]
        assert "3 passed" in preview.json()["body"] and "KILLED" in preview.json()["body"]
    assert not expected


def test_provider_failure_does_not_publish_completed_build(monkeypatch, tmp_path):
    monkeypatch.setenv("W2R_ALLOW_PRIVATE_LIVE", "1")
    monkeypatch.setattr(main, "_builds", deque())
    monkeypatch.setattr(main, "JOBS", tmp_path / "jobs")
    def unexpected_provider(*a, **k):
        raise main.llm.LLMError("private provider details")
    monkeypatch.setattr(main.llm, "chat", unexpected_provider)
    with TestClient(main.app) as client:
        job = client.post("/api/analyze", data={"sample": "board_rooms", "use_cache": "true"}).json()
        result = events(client.post(f"/api/build/{job['job_id']}", json={"graph": job["graph"]}))
        assert [event["type"] for event in result] == ["scaffold", "error"]
        assert "private provider details" not in str(result)
