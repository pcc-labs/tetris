import json

from tetris_agent import run_stats


def write_run(runs_dir, run_id, label, score, pieces, latencies_ms, seed=1, late=()):
    run_dir = runs_dir / run_id
    run_dir.mkdir(parents=True)
    fitness = {"score": score, "pieces_placed": pieces, "policy": {"cost_usd": 0.01, "tokens_per_second": 40.0}}
    (run_dir / "summary.json").write_text(json.dumps({"run_id": run_id, "fitness": fitness}))
    (run_dir / "meta.json").write_text(json.dumps({"label": label}))
    events = [{"event_type": "session", "turn": 0, "data": {"phase": "start", "timer_div": seed}}]
    for turn, ms in enumerate(latencies_ms, start=1):
        events.append(
            {"event_type": "placement_decision", "turn": turn, "data": {"latency_ms": ms, "late": turn in late}}
        )
    (run_dir / "events.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n")
    return run_dir


def test_run_speed_reads_latency_and_late_pieces_off_the_events(tmp_path):
    run_dir = write_run(tmp_path, "20261208-000001-a", "arm", 100, 10, [500, 1000, 1500, 9000], late={4})
    speed = run_stats.run_speed(run_dir)
    assert speed["decisions"] == 4 and speed["late"] == 1
    assert speed["p50_s"] == 1.5 and speed["max_s"] == 9.0


def test_leaderboard_rolls_games_up_by_arm_and_ranks_by_race_score(tmp_path):
    write_run(tmp_path, "20261208-000001-a", "fast", 1000, 100, [700, 800], seed=1)
    write_run(tmp_path, "20261208-000002-b", "fast", 3000, 150, [900], seed=2)
    write_run(tmp_path, "20261208-000003-c", "slow", 0, 10, [20000], seed=1, late={1})
    write_run(tmp_path, "20261207-000001-d", "fast", 9999, 150, [100], seed=1)  # another day

    rows = run_stats.leaderboard(tmp_path, day="20261208")
    assert [r["arm"] for r in rows] == ["fast", "slow"]
    fast = rows[0]
    assert fast["games"] == 2 and fast["seeds"] == [1, 2]
    assert fast["score"] == 2000 and fast["best_score"] == 3000
    assert fast["race_score"] == 2000 + 5 * 125
    assert fast["decisions"] == 3 and fast["p50_s"] == 0.8 and fast["cost_usd"] == 0.02
    assert rows[1]["late"] == 1

    assert [r["games"] for r in run_stats.leaderboard(tmp_path, day="20261208", seeds=[2])] == [1]


def test_an_excluded_run_stays_on_disk_but_out_of_the_means(tmp_path):
    write_run(tmp_path, "20261208-000001-a", "arm", 4000, 150, [700])
    bad = write_run(tmp_path, "20261208-000002-b", "arm", 0, 11, [20000])
    (bad / run_stats.EXCLUDED_MARKER).write_text("wrong effort value\n")

    [row] = run_stats.leaderboard(tmp_path, day="20261208")
    assert row["games"] == 1 and row["score"] == 4000
    assert run_stats.excluded_reason(bad) == "wrong effort value"
    assert run_stats.leaderboard(tmp_path, day="20261208", skip_run_ids={"20261208-000001-a"}) == []


def test_markdown_table_has_a_row_per_arm(tmp_path):
    write_run(tmp_path, "20261208-000001-a", "arm/one", 1000, 100, [700])
    table = run_stats.to_markdown(run_stats.leaderboard(tmp_path, day="20261208"))
    assert table.splitlines()[0].startswith("| arm | games | race")
    assert "| `arm/one` | 1 | 1,500.0 |" in table
