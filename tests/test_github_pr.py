import json, subprocess
from pathlib import Path
from app import github_pr


def test_snapshot_and_preview(tmp_path: Path):
    job = tmp_path / "job"; repo = job / "repo"; repo.mkdir(parents=True)
    (repo / "a.py").write_text("x = 1\n")
    (job / "board.jpg").write_bytes(b"jpg1"); (job / "board.next.jpg").write_bytes(b"jpg2")
    github_pr.ensure_baseline(repo, job / "board.jpg")
    (repo / "a.py").write_text("x = 2\n")
    github_pr.snapshot(repo, 2, job / "board.next.jpg", "v2", branch=f"w2r/resnap-{job.name}-v2")
    log = subprocess.run(["git", "log", "--oneline", "--all"], cwd=repo, capture_output=True, text=True).stdout
    assert len(log.strip().splitlines()) == 2
    assert (repo / "board" / "v1.jpg").exists() and (repo / "board" / "v2.jpg").exists()
    (job / "version").write_text("2")
    (job / "report.v2.json").write_text(json.dumps({
        "version": 2, "summary": ["+ component payments_api"], "mermaid": "graph LR\n a-->b",
        "proofs": [{"invariant": "max 3 active bookings", "caught": True, "file": "services/booking_api/app.py",
                    "mutation": "guard disabled"}],
        "tests": {"ok": True, "passed": 24}, "coverage": {"score": 100, "items": []}, "changed_files": ["+ x.py"]}))
    out = github_pr.open_pr(job, "me/demo", None)
    assert out["preview"] and "KILLED" in out["body"] and "tests green" in out["body"]
    assert (job / "PR_PREVIEW.md").exists()


def test_unverified_pr_is_not_green():
    body = github_pr.pr_body({"version": 2, "proofs": [{"invariant": "r", "caught": False}],
                              "tests": {"ok": True, "passed": 3}}, "me/demo", "b")
    assert "NOT fully verified" in body and "SURVIVED" in body


def test_token_is_redacted():
    assert "secret" not in github_pr._redact("fatal: https://x-access-token:secret@github.com/a/b.git")



def test_publish_against_dedicated_bare_git_and_fake_rest(tmp_path, monkeypatch):
    """Test app linkage with real local git, synthetic files and no network/token."""
    remote = tmp_path / "dedicated-test.git"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(remote)], check=True)
    job = tmp_path / "test-job"
    repo = job / "repo"
    repo.mkdir(parents=True)
    (repo / "README.md").write_text("baseline\n")
    github_pr.ensure_baseline(repo, None)
    (repo / "README.md").write_text("updated\n")
    branch = "w2r/resnap-test-job-v2"
    github_pr.snapshot(repo, 2, None, "update", branch=branch)
    (job / "version").write_text("2")
    (job / "report.v2.json").write_text(json.dumps({
        "version": 2, "summary": ["+ component payments_api"],
        "tests": {"ok": True, "passed": 2}, "proofs": [],
    }))
    git = github_pr._git
    def local_git(path, *args, **kwargs):
        return git(path, *(str(remote) if arg.startswith("https://") else arg for arg in args), **kwargs)
    monkeypatch.setattr(github_pr, "_git", local_git)
    calls = []
    from httpx import Response
    class FakeREST:
        def __init__(self, **kwargs):
            assert kwargs["headers"]["Authorization"] == "Bearer fixture-only"
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def get(self, url):
            assert url.startswith("https://api.github.com/repos/example/fixture")
            if url.endswith("/branches"):
                return Response(200, json=[])
            return Response(200, json={"default_branch": "main"})
        def post(self, url, json):
            calls.append((url, json))
            return Response(201, json={"html_url": "https://github.com/example/fixture/pull/1", "number": 1})
    monkeypatch.setattr(github_pr.httpx, "Client", FakeREST)
    result = github_pr.open_pr(job, "example/fixture", "fixture-only")
    assert result["ok"] and result["number"] == 1
    assert calls[0][0] == "https://api.github.com/repos/example/fixture/pulls"
    assert calls[0][1]["head"] == branch and calls[0][1]["base"] == "main"
    assert "2 passed" in calls[0][1]["body"]
    assert git(remote, "show", "main:README.md") == "baseline"
    assert git(remote, "show", f"{branch}:README.md") == "updated"
