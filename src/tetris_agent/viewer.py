"""Demo viewer: a Game Boy in the browser.

Serves the static shell UI, a replay API over runs/, a live hub — the agent
pushes JSON to /ws/produce, every browser on /ws/live sees it — and the label
deck: every decision of a run with its oracle grade, Jev's typed judgments of
it on request, and the reviewer's verdict written back for the exemplar miner.
"""

import asyncio
import json
import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from tetris_agent import jev, labels, run_stats, traces

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"


class LiveHub:
    """Fan-out: producer messages are rebroadcast to every subscriber."""

    def __init__(self):
        self.subscribers: set[WebSocket] = set()
        # The most recent session-start per slot, replayed to late-joining tabs
        # so a browser opened mid-arm still learns who is playing (a benchmark
        # arm can run for many minutes). A race fills several slots at once, so
        # a late tab needs every live one, not just the newest. Keyed by slot;
        # a slot is dropped on session end.
        self.last_session_start: dict[int, str] = {}

    def note(self, message: str) -> None:
        """Remember session boundaries. Cheap: frames are base64 payloads that
        cannot contain a quoted "session", so they skip the JSON parse."""
        if '"session"' not in message:
            return
        try:
            parsed = json.loads(message)
        except ValueError:
            return
        event = parsed.get("event") or {}
        if event.get("event_type") != "session":
            return
        slot = parsed.get("slot", 0)
        phase = (event.get("data") or {}).get("phase")
        if phase == "start":
            self.last_session_start[slot] = message
        elif phase == "end":
            self.last_session_start.pop(slot, None)

    async def broadcast(self, message: str) -> None:
        dead = []
        for ws in self.subscribers:
            try:
                await ws.send_text(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.subscribers.discard(ws)


def _session_identity(run_dir: Path) -> dict:
    """Seed and mode from the run's opening session event, when it has them.

    The compare picker groups runs by seed — two runs are only the same game
    when they drew the same pieces — and the seed is recorded nowhere else. The
    session start is the first line, so listing a shelf of runs reads one line each.
    """
    try:
        with open(run_dir / "events.jsonl") as f:
            first = json.loads(f.readline() or "{}")
    except (OSError, json.JSONDecodeError):
        return {}
    data = first.get("data") or {}
    if first.get("event_type") != "session":
        return {}
    # The recorded event names the seed by what it is to the emulator: the DIV
    # timer value the game was started on.
    identity = {"seed": data.get("seed", data.get("timer_div")), "mode": data.get("mode")}
    return {k: v for k, v in identity.items() if v is not None}


def _run_summary(run_dir: Path) -> dict | None:
    summary_path = run_dir / "summary.json"
    if not summary_path.exists():
        return None
    try:
        summary = json.loads(summary_path.read_text())
        meta = {}
        meta_path = run_dir / "meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
        return {
            "run_id": summary.get("run_id", run_dir.name),
            "label": meta.get("label", ""),
            "recorded_at": meta.get("recorded_at", ""),
            "fitness": summary.get("fitness", {}),
            "params": summary.get("params", {}),
            **_session_identity(run_dir),
            # Seconds per decision and late pieces, without the raw list.
            "speed": {k: v for k, v in run_stats.run_speed(run_dir).items() if k != "latencies_s"},
            "excluded": run_stats.excluded_reason(run_dir),
        }
    except json.JSONDecodeError:
        logger.warning("unreadable summary in %s", run_dir)
        return None


class LabelBody(BaseModel):
    verdict: str
    note: str = ""
    source: str = "human"
    jev: dict | None = None


def create_app(runs_dir: str | Path = "runs", judge=jev.ask) -> FastAPI:
    """`judge` is the Jev call; tests pass a stand-in so nothing leaves the box."""
    runs_dir = Path(runs_dir)
    app = FastAPI(title="tetris-agent viewer")
    hub = LiveHub()
    app.state.hub = hub
    app.state.input_peers = set()
    # Grading a human run is ~13 ms a piece, so a long run is a noticeable
    # pause on every visit; labels change, decisions don't, so cache the
    # decisions per run and merge labels on the way out.
    decision_cache: dict[str, list[dict]] = {}

    def run_dir_or_404(run_id: str) -> Path:
        run_dir = runs_dir / run_id
        if _run_summary(run_dir) is None:
            raise HTTPException(status_code=404, detail="run not found")
        return run_dir

    def decisions_for(run_id: str) -> list[dict]:
        run_dir = run_dir_or_404(run_id)
        if run_id not in decision_cache:
            decision_cache[run_id] = traces.decisions(run_dir)
        current = labels.load_labels(run_dir)
        return [{**d, "label": current.get(d["turn"])} for d in decision_cache[run_id]]

    @app.middleware("http")
    async def no_stale_frontend(request, call_next):
        # A cached app.js from before a code change silently breaks browser
        # play (keys go nowhere). Dev tool: every tab revalidates, 304s are cheap.
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static"):
            response.headers["cache-control"] = "no-cache"
        return response

    @app.get("/")
    async def index():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/runs")
    async def list_runs():
        runs = []
        if runs_dir.exists():
            for run_dir in sorted(runs_dir.iterdir(), reverse=True):
                summary = _run_summary(run_dir)
                if summary:
                    frames_dir = run_dir / "frames"
                    summary["frame_count"] = len(list(frames_dir.glob("*.png"))) if frames_dir.exists() else 0
                    runs.append(summary)
        return runs

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str):
        run_dir = runs_dir / run_id
        summary = _run_summary(run_dir)
        if summary is None:
            raise HTTPException(status_code=404, detail="run not found")
        events = []
        events_path = run_dir / "events.jsonl"
        if events_path.exists():
            events = [json.loads(line) for line in events_path.read_text().splitlines() if line]
        frames_dir = run_dir / "frames"
        frame_names = sorted(f.name for f in frames_dir.glob("*.png")) if frames_dir.exists() else []
        summary["events"] = events
        summary["frames"] = [f"/api/runs/{run_id}/frames/{name}" for name in frame_names]
        return summary

    @app.get("/api/runs/{run_id}/frames/{name}")
    async def run_frame(run_id: str, name: str):
        path = (runs_dir / run_id / "frames" / name).resolve()
        if not path.is_file() or runs_dir.resolve() not in path.parents:
            raise HTTPException(status_code=404, detail="frame not found")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/runs/{run_id}/decisions")
    async def run_decisions(run_id: str):
        """Every verified decision with its grade and any verdict on it, plus
        how many pieces the run placed — the gap is what the replay could not
        reconstruct (a tuck, a misread), and the deck shows it."""
        return {"decisions": decisions_for(run_id), "placed": traces.placed_count(runs_dir / run_id)}

    @app.put("/api/runs/{run_id}/labels/{turn}")
    async def put_label(run_id: str, turn: int, body: LabelBody):
        run_dir = run_dir_or_404(run_id)
        if body.verdict not in labels.VERDICTS:
            raise HTTPException(status_code=422, detail=f"verdict must be one of {labels.VERDICTS}")
        if turn not in {d["turn"] for d in decisions_for(run_id)}:
            raise HTTPException(status_code=404, detail="no verified decision on that turn")
        return labels.set_label(run_dir, turn, body.verdict, note=body.note, source=body.source, jev=body.jev)

    @app.delete("/api/runs/{run_id}/labels/{turn}")
    async def delete_label(run_id: str, turn: int):
        run_dir = run_dir_or_404(run_id)
        if not labels.clear_label(run_dir, turn):
            raise HTTPException(status_code=404, detail="no label on that turn")
        return {"cleared": turn}

    @app.get("/api/jev/questions")
    async def jev_questions():
        """What the deck renders, and whether this box can ask Jev at all."""
        return {"questions": jev.PUBLIC_QUESTIONS, "groups": jev.GROUPS, "setup": jev.setup_state()}

    @app.post("/api/runs/{run_id}/decisions/{turn}/judge")
    async def judge_decision(run_id: str, turn: int):
        """Ask Jev every question about one decision. The state is built here
        from the run, so the browser sends nothing but the turn."""
        if not jev.is_configured():
            # 503 with the setup state, so the deck can say what is missing.
            raise HTTPException(status_code=503, detail={"reason": "unconfigured", "setup": jev.setup_state()})
        decision = next((d for d in decisions_for(run_id) if d["turn"] == turn), None)
        if decision is None:
            raise HTTPException(status_code=404, detail="no verified decision on that turn")
        try:
            result = await asyncio.to_thread(judge, jev.decision_state(decision))
        except Exception as err:
            logger.warning("jev: %s", err)
            raise HTTPException(status_code=502, detail={"reason": "upstream", "error": str(err)}) from err
        return {
            "turn": turn,
            "answers": result.get("answers", {}),
            "usage": result.get("usage"),
            "model": result.get("model"),
        }

    @app.get("/api/leaderboard")
    async def leaderboard(day: str | None = None, seeds: str | None = None):
        """Recorded runs rolled up by arm, for one day of runs (the newest by default).

        This is the table a campaign split across several `tetris-bench`
        invocations never got: each wrote its own results file, but every game
        is in `runs/`.
        """
        days = run_stats.recorded_days(runs_dir)
        chosen = day if day in days else (days[0] if days else None)
        wanted = [int(s) for s in seeds.split(",") if s.strip().lstrip("-").isdigit()] if seeds else None
        rows = run_stats.leaderboard(runs_dir, day=chosen, seeds=wanted) if chosen else []
        return {"day": chosen, "days": days, "rows": rows}

    @app.get("/api/benchmarks")
    async def list_benchmarks():
        """Newest benchmark run first: its ranked summary rows."""
        bench_dir = Path("data/benchmarks")
        out = []
        if bench_dir.exists():
            for path in sorted(bench_dir.glob("benchmark-*.json"), reverse=True):
                try:
                    saved = json.loads(path.read_text())
                except json.JSONDecodeError:
                    logger.warning("unreadable benchmark %s", path)
                    continue
                out.append(
                    {
                        "id": path.stem,
                        "recorded_at": saved.get("recorded_at", ""),
                        # A race's latency columns describe a contended clock;
                        # the leaderboard says so rather than letting the rows
                        # pass as serially measured.
                        "race": saved.get("race", False),
                        "lanes": saved.get("lanes"),
                        # Lane order, with whichever runs were kept: this is how
                        # the RACE tab replays all four after a reload, when the
                        # live session that named them is long gone.
                        "lane_runs": [
                            {"arm": r.get("arm", ""), "run_id": r.get("run_id", "")}
                            for r in saved.get("runs", [])
                            if r.get("run_id")
                        ],
                        "summary": saved.get("summary", []),
                    }
                )
        return out

    @app.websocket("/ws/produce")
    async def ws_produce(ws: WebSocket):
        await ws.accept()
        try:
            while True:
                message = await ws.receive_text()
                hub.note(message)
                await hub.broadcast(message)
        except WebSocketDisconnect:
            pass

    @app.websocket("/ws/input")
    async def ws_input(ws: WebSocket):
        # Echo hub for browser play: the browser writes keystrokes, the game
        # process reads them. Every peer hears everyone but itself, so the
        # endpoint doesn't care which side is which.
        await ws.accept()
        peers: set[WebSocket] = app.state.input_peers
        peers.add(ws)
        try:
            while True:
                message = await ws.receive_text()
                dead = []
                for peer in peers:
                    if peer is ws:
                        continue
                    try:
                        await peer.send_text(message)
                    except Exception:
                        dead.append(peer)
                for peer in dead:
                    peers.discard(peer)
        except WebSocketDisconnect:
            pass
        finally:
            peers.discard(ws)

    @app.websocket("/ws/live")
    async def ws_live(ws: WebSocket):
        await ws.accept()
        # Replay before subscribing, so every identity precedes any broadcast
        # this tab sees. Sorted by slot: the grid fills left-to-right rather
        # than in whatever order the lanes happened to start.
        for slot in sorted(hub.last_session_start):
            try:
                await ws.send_text(hub.last_session_start[slot])
            except Exception:
                pass
        hub.subscribers.add(ws)
        try:
            while True:
                # Keep the connection open; subscribers only listen.
                await asyncio.sleep(3600)
        except (WebSocketDisconnect, asyncio.CancelledError):
            pass
        finally:
            hub.subscribers.discard(ws)

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


def main(argv=None) -> int:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(prog="tetris-viewer")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)

    uvicorn.run(create_app(args.runs_dir), host=args.host, port=args.port)
    return 0
