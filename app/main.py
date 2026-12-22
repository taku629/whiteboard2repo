"""Whiteboard2Repo web app (FastAPI)."""
from __future__ import annotations

import io
import json
import logging
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import deque
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

import re

from . import agent, llm, scaffold, vision
from . import diff as diffmod
from . import github_pr

HERE = Path(__file__).parent
ROOT = HERE.parent
SAMPLES = ROOT / "samples"
JOBS = Path(os.getenv("JOBS_DIR", Path(tempfile.gettempdir()) / "w2r_jobs"))
HOURLY_LIMIT = int(os.getenv("HOURLY_BUILD_LIMIT", "20"))

app = FastAPI(title="Whiteboard2Repo")
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
app.mount("/samples", StaticFiles(directory=SAMPLES), name="samples")

REVIEW_GRAPHS = ROOT / "review"
LOG = logging.getLogger(__name__)

def _live_enabled() -> bool:
    return os.getenv("W2R_ALLOW_PRIVATE_LIVE") == "1"

def _require_private_live() -> None:
    if not _live_enabled():
        raise HTTPException(403, "Live processing is disabled. Try the recorded sample at /review.")

def _provider_read(data: bytes, hints: list | None = None) -> dict[str, Any]:
    try:
        return vision.read_board(data, hints)
    except (OSError, ValueError) as exc:
        raise HTTPException(422, "Cannot read this board. Check the image or try the recorded sample at /review.") from exc
    except llm.LLMError as exc:
        LOG.warning("board_analysis_failed code=%s upstream_status=%s",
                    exc.code, exc.upstream_status)
        status = 502 if exc.code in {"upstream_invalid_response", "upstream_invalid_graph"} else 503
        raise HTTPException(status, "Live model unavailable. Try the recorded sample at /review.") from None

_builds: deque[float] = deque()
_lock = threading.Lock()


def _rate_ok() -> bool:
    now = time.time()
    with _lock:
        while _builds and now - _builds[0] > 3600:
            _builds.popleft()
        if len(_builds) >= HOURLY_LIMIT:
            return False
        _builds.append(now)
        return True


def _job(job_id: str) -> Path:
    if not job_id.replace("-", "").isalnum():
        raise HTTPException(400, "bad job id")
    p = JOBS / job_id
    if not p.exists():
        raise HTTPException(404, "job not found")
    return p


@app.get("/")
def index() -> FileResponse:
    return FileResponse(HERE / "static" / ("index.html" if _live_enabled() else "review.html"))


@app.get("/review")
def review_page() -> FileResponse:
    return FileResponse(HERE / "static" / "review.html")


@app.get("/api/review/room-booking")
def review_data() -> dict[str, Any]:
    """Recalculate the diff of two fixed, recorded graphs, without model or writes."""
    old = json.loads((REVIEW_GRAPHS / "room-v1.json").read_text(encoding="utf-8"))
    new = json.loads((REVIEW_GRAPHS / "room-v2.json").read_text(encoding="utf-8"))
    diff = diffmod.diff_graphs(old, new)
    return {"mode": "recorded", "before": old, "after": new,
            "summary": diffmod.summary_lines(diff), "mermaid": vision.to_mermaid(old),
            "diff_mermaid": diffmod.to_mermaid_diff(old, diff)}


@app.get("/api/review/room-booking/download")
def review_download() -> FileResponse:
    """Serve one checked-in historical source archive, never visitor jobs."""
    return FileResponse(REVIEW_GRAPHS / "room-v2-source.zip", media_type="application/zip",
                        filename="whiteboard2repo-recorded-source.zip",
                        headers={"X-Content-Type-Options": "nosniff"})


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "model": llm.MODEL, "mode": "private-live" if _live_enabled() else "recorded"}


@app.get("/api/samples")
def samples() -> list[dict[str, Any]]:
    out = []
    for p in sorted(SAMPLES.glob("*.jpg")):
        m = re.match(r"(.+)_v(\d+)$", p.stem)
        out.append({"name": p.stem, "image": f"/samples/{p.name}",
                    "update_of": m.group(1) if m else None,
                    "sam": (SAMPLES / f"{p.stem}.sam.json").exists(),
                    "sam_overlay": f"/samples/{p.stem}.sam.png" if (SAMPLES / f"{p.stem}.sam.png").exists() else None})
    return out


@app.post("/api/analyze", dependencies=[Depends(_require_private_live)])
async def analyze(file: UploadFile | None = File(None), sample: str | None = Form(None),
                  use_cache: bool = Form(False)) -> JSONResponse:
    sam_hints = None
    if sample:
        src = SAMPLES / f"{Path(sample).name}.jpg"
        if not src.exists():
            raise HTTPException(404, "unknown sample")
        data = src.read_bytes()
        sam_file = SAMPLES / f"{src.stem}.sam.json"
        if sam_file.exists():
            sam_hints = json.loads(sam_file.read_text()).get("regions")
        cached = SAMPLES / f"{src.stem}.graph.json"
        if use_cache and cached.exists():
            graph = json.loads(cached.read_text())
        else:
            graph = _provider_read(data, sam_hints)
    else:
        if file is None:
            raise HTTPException(400, "upload an image or pick a sample")
        data = await file.read(8_000_001)
        if len(data) > 8_000_000:
            raise HTTPException(413, "image too large (8 MB max)")
        graph = _provider_read(data)
    job_id = uuid.uuid4().hex[:12]
    d = JOBS / job_id
    d.mkdir(parents=True)
    (d / "board.jpg").write_bytes(data)
    (d / "graph.json").write_text(json.dumps(graph))
    return JSONResponse({"job_id": job_id, "graph": graph, "mermaid": vision.to_mermaid(graph),
                         "sam_regions": sam_hints or []})


@app.post("/api/build/{job_id}", dependencies=[Depends(_require_private_live)])
async def build(job_id: str, request: Request) -> StreamingResponse:
    d = _job(job_id)
    body = await request.json()
    graph = vision.normalize_graph(body.get("graph") or json.loads((d / "graph.json").read_text()))
    for k in ("image_size", "model", "sam_grounded"):
        graph[k] = json.loads((d / "graph.json").read_text()).get(k)
    if not _rate_ok():
        raise HTTPException(429, "demo build limit reached for this hour - try again later")
    repo = d / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    # the graph the repo was built from (after user edits) is version 1 of the board history
    (d / "built.json").write_text(json.dumps(graph))
    (d / "graph.v1.json").write_text(json.dumps(graph))
    (d / "version").write_text("1")

    def stream():
        def sse(ev: dict) -> str:
            return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        t0 = time.time()
        files = scaffold.build(graph, repo)
        yield sse({"type": "scaffold", "files": files, "mermaid": vision.to_mermaid(graph)})
        try:
            for ev in agent.run(graph, repo):
                ev["t"] = round(time.time() - t0, 1)
                yield sse(ev)
        except Exception:  # pragma: no cover
            yield sse({"type": "error", "text": "Live processing failed. See the recorded demo at /review."})
            return
        if graph.get("notes"):
            yield sse({"type": "proving", "t": round(time.time() - t0, 1)})
            try:
                proofs = agent.prove_invariants(graph, repo)
            except Exception:  # pragma: no cover
                proofs = [{"invariant": "-", "caught": None, "detail": "Live mutation verification failed"}]
            yield sse({"type": "proof", "results": proofs, "t": round(time.time() - t0, 1)})
        cov = agent.coverage(graph, repo)
        cov["t"] = round(time.time() - t0, 1)
        (d / "coverage.json").write_text(json.dumps(cov))
        yield sse({"type": "coverage", **cov, "files": agent.Workspace(repo).list_files().splitlines(),
                   "download": f"/api/download/{job_id}"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _read_upload_or_sample(data: bytes | None, sample: str | None, use_cache: bool) -> dict[str, Any]:
    if sample:
        src = SAMPLES / f"{Path(sample).name}.jpg"
        if not src.exists():
            raise HTTPException(404, "unknown sample")
        cached = SAMPLES / f"{src.stem}.graph.json"
        if use_cache and cached.exists():
            return json.loads(cached.read_text())
        sam_file = SAMPLES / f"{src.stem}.sam.json"
        hints = json.loads(sam_file.read_text()).get("regions") if sam_file.exists() else None
        return _provider_read(src.read_bytes(), hints)
    if not data:
        raise HTTPException(400, "upload an image or pick a sample")
    if len(data) > 8_000_000:
        raise HTTPException(413, "image too large (8 MB max)")
    return _provider_read(data)


@app.post("/api/resnap/{job_id}", dependencies=[Depends(_require_private_live)])
async def resnap(job_id: str, file: UploadFile | None = File(None), sample: str | None = Form(None),
                 use_cache: bool = Form(False)) -> JSONResponse:
    """Read an updated photo of the same whiteboard and diff it against the built board."""
    d = _job(job_id)
    if not (d / "built.json").exists():
        raise HTTPException(409, "build the first version before re-snapping")
    old = json.loads((d / "built.json").read_text())
    data = await file.read(8_000_001) if file is not None else None
    new = _read_upload_or_sample(data, sample, use_cache)
    if data:
        (d / "board.next.jpg").write_bytes(data)
    elif sample and (SAMPLES / f"{Path(sample).name}.jpg").exists():
        shutil.copy(SAMPLES / f"{Path(sample).name}.jpg", d / "board.next.jpg")
    df = diffmod.diff_graphs(old, new)
    (d / "pending.json").write_text(json.dumps(df["aligned"]))
    return JSONResponse({"job_id": job_id, "graph": df["aligned"], "diff": {k: df[k] for k in
                         ("components", "edges", "invariants", "empty", "count")},
                         "summary": diffmod.summary_lines(df),
                         "mermaid": diffmod.to_mermaid_diff(old, df)})


@app.post("/api/update/{job_id}", dependencies=[Depends(_require_private_live)])
async def update(job_id: str, request: Request) -> StreamingResponse:
    """Apply the re-snapped board to the existing repo (SSE stream like /api/build)."""
    d = _job(job_id)
    repo = d / "repo"
    if not repo.exists() or not (d / "built.json").exists():
        raise HTTPException(409, "nothing built yet")
    body = await request.json()
    old = json.loads((d / "built.json").read_text())
    pending = body.get("graph")
    if pending is None:
        if not (d / "pending.json").exists():
            raise HTTPException(409, "read the updated board before applying changes")
        pending = json.loads((d / "pending.json").read_text())
    new = vision.normalize_graph(pending)
    for k in ("image_size", "model", "sam_grounded"):
        new[k] = pending.get(k)
    df = diffmod.diff_graphs(old, new)
    graph = df["aligned"]
    if not _rate_ok():
        raise HTTPException(429, "demo build limit reached for this hour - try again later")

    def stream():
        def sse(ev: dict) -> str:
            return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
        t0 = time.time()
        changed: list[str] = []
        baseline_ok = False
        try:
            github_pr.ensure_baseline(repo, d / "board.jpg")
            baseline_ok = True
        except Exception:  # pragma: no cover - git missing
            yield sse({"type": "thought", "text": "Git snapshot could not be created."})
        try:
            for ev in agent.update(old, new, repo, df):
                ev["t"] = round(time.time() - t0, 1)
                if ev.get("type") == "changes":
                    changed = [f"+ {f}" for f in ev.get("added", [])] + [f"~ {f}" for f in ev.get("modified", [])] + \
                              [f"- {f}" for f in ev.get("deleted", []) or []]
                yield sse(ev)
        except Exception:  # pragma: no cover
            yield sse({"type": "error", "text": "Live processing failed. See the recorded demo at /review."})
            return
        new_notes = df["invariants"]["added"]
        proofs: list[dict[str, Any]] = []
        if new_notes:
            yield sse({"type": "proving", "t": round(time.time() - t0, 1)})
            try:
                proofs = agent.prove_invariants(graph, repo, new_notes)
            except Exception:  # pragma: no cover
                proofs = [{"invariant": "-", "caught": None, "detail": "Live mutation verification failed"}]
            yield sse({"type": "proof", "results": proofs, "t": round(time.time() - t0, 1)})
        cov = agent.coverage(graph, repo)
        cov["t"] = round(time.time() - t0, 1)
        v = int((d / "version").read_text() or "1") + 1
        (d / f"graph.v{v}.json").write_text(json.dumps(graph))
        (d / "version").write_text(str(v))
        (d / "built.json").write_text(json.dumps(graph))
        (d / "coverage.json").write_text(json.dumps(cov))
        tests = {"ok": cov["tests_ok"], **cov["counts"]}
        can_pr = False
        if baseline_ok:
            try:
                github_pr.snapshot(repo, v, d / "board.next.jpg", f"Re-snap: board v{v-1} -> v{v}\n\n" +
                                   "\n".join(diffmod.summary_lines(df)), branch=f"w2r/resnap-{job_id}-v{v}")
                can_pr = True
            except Exception:  # pragma: no cover - git missing
                yield sse({"type": "thought", "text": "Git snapshot could not be created."})
        (d / f"report.v{v}.json").write_text(json.dumps({
            "version": v, "can_pr": can_pr, "summary": diffmod.summary_lines(df), "mermaid": diffmod.to_mermaid_diff(old, df),
            "proofs": proofs, "tests": tests, "coverage": cov, "changed_files": changed}))
        yield sse({"type": "coverage", **cov, "version": v, "can_pr": can_pr,
                   "files": agent.Workspace(repo).list_files().splitlines(),
                   "download": f"/api/download/{job_id}"})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/github/{job_id}/pr", dependencies=[Depends(_require_private_live)])
async def github_pr_open(job_id: str, request: Request) -> JSONResponse:
    """Push the re-snapped update to a dedicated GitHub repo and open a Pull Request."""
    d = _job(job_id)
    try:
        body = await request.json()
    except Exception:
        body = {}
    configured = github_pr.target_repo()
    token = os.getenv("GITHUB_TOKEN")
    if token and (os.getenv("W2R_ALLOW_PRIVATE_GITHUB") != "1" or not configured):
        raise HTTPException(403, "GitHub writes require private opt-in and a designated test repository")
    target = configured or (body.get("repo") if isinstance(body, dict) else None)
    if not isinstance(target, str) or not re.fullmatch(r"[\w.-]+/[\w.-]+", target):
        raise HTTPException(400, "set W2R_GITHUB_REPO=owner/repo (a dedicated, initially empty repo)")
    version = (d / "version").read_text() if (d / "version").is_file() else ""
    if not version.isdigit() or int(version) < 2:
        raise HTTPException(409, "apply an update with a saved Git snapshot first")
    report = d / f"report.v{version}.json"
    if not report.is_file() or json.loads(report.read_text()).get("can_pr") is not True:
        raise HTTPException(409, "a successful Git snapshot is required to create a PR")
    try:
        return JSONResponse(github_pr.open_pr(d, target, token))
    except RuntimeError as exc:
        raise HTTPException(400, "GitHub PR could not be created. Check the designated test repository and configuration.") from exc


@app.get("/api/file/{job_id}", dependencies=[Depends(_require_private_live)])
def get_file(job_id: str, path: str) -> JSONResponse:
    ws = agent.Workspace(_job(job_id) / "repo")
    return JSONResponse({"path": path, "content": ws.read_file(path)})


@app.get("/api/download/{job_id}", dependencies=[Depends(_require_private_live)])
def download(job_id: str) -> StreamingResponse:
    repo = _job(job_id) / "repo"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in repo.rglob("*"):
            if p.is_file() and "__pycache__" not in p.parts and ".pytest_cache" not in p.parts and ".git" not in p.parts:
                z.write(p, f"whiteboard2repo-{job_id}/{p.relative_to(repo)}")
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f"attachment; filename=whiteboard2repo-{job_id}.zip"})
