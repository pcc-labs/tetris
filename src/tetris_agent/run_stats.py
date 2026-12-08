"""Speed and outcome figures read back off recorded runs.

`tetris-bench` writes one results file per invocation, so a campaign run as
several invocations — one arm at a time, or a few groups side by side — has no
single table anywhere. The runs themselves are all in `runs/`, each with its
events and its fitness, and that is enough to rebuild one: this module reads
per-decision latency off a run's events and rolls runs up by arm.

The viewer serves these (`/api/runs` carries a run's `speed`, `/api/leaderboard`
the roll-up) and `tetris-leaderboard` prints the same roll-up as a Markdown
table for `benchmarks/`.
"""

import argparse
import json
import statistics
from pathlib import Path

from tetris_agent.fitness import race_score

# (path, mtime) -> speed. A run's events never change once it is finalized, and
# the viewer lists every run on each visit to a tab.
_SPEED_CACHE: dict[tuple[str, float], dict] = {}


def _quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


EXCLUDED_MARKER = "EXCLUDED"


def excluded_reason(run_dir: Path) -> str | None:
    """Why this run is kept out of the tables, or None if it counts.

    A run played under a misconfiguration is still a recording worth keeping —
    it is evidence of the misconfiguration — but it shares its arm's name with
    the good runs and would drag their means. A file named EXCLUDED in the run
    directory, holding the reason, takes it out of the roll-up without deleting it.
    """
    marker = Path(run_dir) / EXCLUDED_MARKER
    if not marker.is_file():
        return None
    return marker.read_text().strip() or "excluded"


def read_events(run_dir: Path) -> list[dict]:
    path = Path(run_dir) / "events.jsonl"
    if not path.is_file():
        return []
    events = []
    for line in path.read_text().splitlines():
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events


def run_speed(run_dir: Path) -> dict:
    """How fast this run's policy answered: seconds per decision, and how many came too late.

    Empty for a run with no timed decisions (a solver's are instant and carry
    no latency worth a column; a human's are not decisions in this sense).
    """
    path = Path(run_dir) / "events.jsonl"
    try:
        key = (str(path), path.stat().st_mtime)
    except OSError:
        return {}
    if key not in _SPEED_CACHE:
        decisions = [e.get("data") or {} for e in read_events(run_dir) if e.get("event_type") == "placement_decision"]
        secs = [d["latency_ms"] / 1000 for d in decisions if d.get("latency_ms")]
        speed = {}
        if secs:
            speed = {
                "decisions": len(secs),
                "p50_s": round(_quantile(secs, 0.5), 2),
                "p90_s": round(_quantile(secs, 0.9), 2),
                "max_s": round(max(secs), 2),
                "late": sum(1 for d in decisions if d.get("late")),
                "latencies_s": [round(s, 3) for s in secs],
            }
        _SPEED_CACHE[key] = speed
    return _SPEED_CACHE[key]


def _session_start(run_dir: Path) -> dict:
    try:
        with open(Path(run_dir) / "events.jsonl") as f:
            first = json.loads(f.readline() or "{}")
    except (OSError, json.JSONDecodeError):
        return {}
    return (first.get("data") or {}) if first.get("event_type") == "session" else {}


def recorded_days(runs_dir: Path) -> list[str]:
    """Days that have runs, newest first, as the YYYYMMDD a run id starts with."""
    runs_dir = Path(runs_dir)
    if not runs_dir.exists():
        return []
    days = {d.name[:8] for d in runs_dir.iterdir() if (d / "summary.json").is_file() and d.name[:8].isdigit()}
    return sorted(days, reverse=True)


def race_run_ids(bench_dir: Path = Path("data/benchmarks")) -> set[str]:
    """Run ids that were lanes of a `--race`, from the results files that say so.

    A race's lanes share the machine's cores and one wall clock, so their
    latency is contended, and a race adds one more game on its seed to arms
    that were also benchmarked alone. A serial table leaves them out.
    """
    ids: set[str] = set()
    for path in Path(bench_dir).glob("benchmark-*.json") if Path(bench_dir).exists() else []:
        try:
            saved = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        if saved.get("race"):
            ids.update(r.get("run_id", "") for r in saved.get("runs", []))
    ids.discard("")
    return ids


def leaderboard(
    runs_dir: Path,
    day: str | None = None,
    seeds: list[int] | None = None,
    skip_run_ids: set[str] | None = None,
) -> list[dict]:
    """One row per arm over the runs recorded on `day`, ranked by mean race score.

    An arm is a run's label, so the same model at another effort or harness is
    another row. Means are over games; latency quantiles are over every timed
    decision of every game, which is what a player of that arm would feel.
    `seeds` narrows to games that drew those pieces.
    """
    runs_dir = Path(runs_dir)
    arms: dict[str, list[dict]] = {}
    for run_dir in sorted(runs_dir.iterdir()) if runs_dir.exists() else []:
        if day and not run_dir.name.startswith(day):
            continue
        if excluded_reason(run_dir) is not None or run_dir.name in (skip_run_ids or ()):
            continue
        try:
            fitness = json.loads((run_dir / "summary.json").read_text()).get("fitness", {})
            label = json.loads((run_dir / "meta.json").read_text()).get("label", "")
        except (OSError, json.JSONDecodeError):
            continue
        start = _session_start(run_dir)
        seed = start.get("seed", start.get("timer_div"))
        if seeds and seed not in seeds:
            continue
        arms.setdefault(label or run_dir.name, []).append(
            {"fitness": fitness, "seed": seed, "speed": run_speed(run_dir), "run_id": run_dir.name}
        )

    rows = []
    for arm, games in arms.items():
        n = len(games)
        policy = [g["fitness"].get("policy") or {} for g in games]
        secs = [s for g in games for s in g["speed"].get("latencies_s", [])]
        tok_s = [p["tokens_per_second"] for p in policy if p.get("tokens_per_second")]
        row = {
            "arm": arm,
            "games": n,
            "seeds": sorted({g["seed"] for g in games if g["seed"] is not None}),
            "race_score": round(sum(race_score(g["fitness"]) for g in games) / n, 1),
            "score": round(sum(g["fitness"].get("score", 0) for g in games) / n, 1),
            "best_score": max(g["fitness"].get("score", 0) for g in games),
            "lines": round(sum(g["fitness"].get("lines", 0) for g in games) / n, 1),
            "pieces": round(sum(g["fitness"].get("pieces_placed", 0) for g in games) / n, 1),
            "topped_out": sum(1 for g in games if g["fitness"].get("topped_out")),
            "decisions": len(secs),
            "p50_s": round(_quantile(secs, 0.5), 2) if secs else None,
            "p90_s": round(_quantile(secs, 0.9), 2) if secs else None,
            "max_s": round(max(secs), 2) if secs else None,
            "late": sum(g["speed"].get("late", 0) for g in games),
            "api_errors": sum(p.get("api_errors", 0) or 0 for p in policy),
            "tok_s": round(statistics.mean(tok_s), 1) if tok_s else None,
            "cost_usd": round(sum(p.get("cost_usd", 0) or 0 for p in policy), 4),
            "run_ids": [g["run_id"] for g in games],
        }
        rows.append(row)
    return sorted(rows, key=lambda r: r["race_score"], reverse=True)


MARKDOWN_COLUMNS = [
    ("arm", "arm"),
    ("games", "games"),
    ("race_score", "race"),
    ("score", "score"),
    ("best_score", "best"),
    ("pieces", "pieces"),
    ("topped_out", "topped out"),
    ("p50_s", "s/decision p50"),
    ("p90_s", "p90"),
    ("max_s", "worst"),
    ("late", "late"),
    ("api_errors", "api err"),
    ("tok_s", "tok/s"),
    ("cost_usd", "cost $"),
]


def to_markdown(rows: list[dict]) -> str:
    def cell(row: dict, key: str) -> str:
        value = row.get(key)
        if value is None:
            return "—"
        if key == "arm":
            return f"`{value}`"
        if key == "cost_usd":
            return f"{value:.2f}" if value else "0"
        if isinstance(value, float):
            return f"{value:,.1f}" if key in ("race_score", "score", "pieces", "tok_s") else f"{value:.1f}"
        return f"{value:,}" if isinstance(value, int) else str(value)

    lines = [
        "| " + " | ".join(label for _, label in MARKDOWN_COLUMNS) + " |",
        "|" + "|".join("---" for _ in MARKDOWN_COLUMNS) + "|",
    ]
    lines += ["| " + " | ".join(cell(row, key) for key, _ in MARKDOWN_COLUMNS) + " |" for row in rows]
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="tetris-leaderboard",
        description="Roll recorded runs up by arm and print the table as Markdown",
    )
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--day", help="YYYYMMDD; default is the newest day with runs")
    parser.add_argument("--seeds", nargs="+", type=lambda s: int(s, 0), help="only games on these seeds")
    parser.add_argument("--match", help="only arms whose name contains this text")
    parser.add_argument(
        "--serial-only", action="store_true", help="leave out games that were lanes of a --race"
    )
    args = parser.parse_args(argv)

    days = recorded_days(Path(args.runs_dir))
    if not days:
        print(f"no recorded runs under {args.runs_dir}")
        return 1
    skip = race_run_ids() if args.serial_only else None
    rows = leaderboard(Path(args.runs_dir), day=args.day or days[0], seeds=args.seeds, skip_run_ids=skip)
    if args.match:
        rows = [r for r in rows if args.match in r["arm"]]
    print(to_markdown(rows))
    return 0
