# 2026-12-08 — Hyperbolic models, thinking off

First benchmark of models served by Hyperbolic Inference
(`https://api.hyperbolic.ai/inference/v1`, `hyperbolic/<model id>` arms). The question:
with thinking off, which of the provider's models plays best, and how fast do they answer?

## Screen

The reference screen from [`README.md`](README.md): 150 pieces, seeds 1 2 3, live gravity
at level 0, `features` harness, effort pinned off. One arm per model, no Jev.

    uv run --env-file .env tetris-bench --models hyperbolic/<model> --harnesses features \
        --efforts off --fixed-effort --seeds 0x01 0x02 0x03 --record

Run as five `tetris-bench` processes side by side (two models each), so the emulators
shared this laptop's cores; the model calls did not share anything. Treat latency
differences of a few tenths of a second as noise. Every game kept its frames
(`--record`), so each row can be replayed in the viewer's RACE tab.

## Result

Ranked by race score (score + 5 per piece placed), means over three games. Latency is
seconds per decision over every decision of the three games.

| arm | race | score | best | pieces | topped out | s/decision p50 | p90 | worst | late | tok/s | cost $ (3 games) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `heuristic` (control) | 6,903 | 6,153 | 6,760 | 150.0 | 0 of 3 | — | — | — | — | — | 0 |
| `glm-5.3-flash` | 5,687 | 5,087 | 8,200 | 120.0 | 1 of 3 | 0.7 | 1.1 | 5.2 | 0 | 81 | 0.07 |
| `deepseek-v4.1-flash` | 4,108 | 3,567 | 7,520 | 108.3 | 2 of 3 | 0.7 | 1.2 | 6.1 | 2 | 41 | 0.12 |
| `hy4-preview` | 2,538 | 2,093 | 4,880 | 89.0 | 3 of 3 | 1.6 | 1.8 | 4.3 | 2 | 22 | 0.27 |
| `glm-5.3` | 2,427 | 1,993 | 2,100 | 86.7 | 3 of 3 | 1.2 | 3.4 | 13.6 | 4 | 49 | 0.48 |
| `mimo-v2.6-flash` | 2,180 | 1,733 | 2,620 | 89.3 | 3 of 3 | 1.4 | 2.3 | 14.8 | 8 | 18 | 0.04 |
| `nemotron-3-ultra-550b-a55b` | 1,903 | 1,520 | 3,860 | 76.7 | 3 of 3 | 0.7 | 1.5 | 11.8 | 3 | 38 | 0.18 |
| `kimi-k3` | 1,725 | 1,320 | 2,040 | 81.0 | 3 of 3 | 1.2 | 1.8 | 3.9 | 1 | 31 | 1.20 |
| `deepseek-v4-flash-0731` | 1,393 | 1,020 | 1,460 | 74.7 | 3 of 3 | 0.7 | 1.5 | 4.1 | 4 | 33 | 0.02 |
| `minimax-m3` | 827 | 560 | 740 | 53.3 | 3 of 3 | 1.4 | 2.2 | 10.6 | 5 | 24 | 0.06 |

Every model arm is `hyperbolic/<model>/features/off+live+fixed`. No arm had an API error.
The heuristic row is the control from the same day (six games, two per seed, identical
because it is deterministic). Total spend for the nine model arms: $2.44.

### Per game (score, pieces placed)

| model | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| `heuristic` | 6,380 · 150 | 5,320 · 150 | 6,760 · 150 |
| `glm-5.3-flash` | 480 · 60 | 6,580 · 150 | 8,200 · 150 |
| `deepseek-v4.1-flash` | 2,160 · 97 | 7,520 · 150 | 1,020 · 78 |
| `hy4-preview` | 280 · 49 | 4,880 · 137 | 1,120 · 81 |
| `glm-5.3` | 1,940 · 76 | 1,940 · 94 | 2,100 · 90 |
| `mimo-v2.6-flash` | 2,620 · 107 | 1,500 · 84 | 1,080 · 77 |
| `nemotron-3-ultra-550b-a55b` | 320 · 46 | 3,860 · 130 | 380 · 54 |
| `kimi-k3` | 2,040 · 97 | 560 · 63 | 1,360 · 83 |
| `deepseek-v4-flash-0731` | 1,040 · 76 | 560 · 63 | 1,460 · 85 |
| `minimax-m3` | 740 · 56 | 660 · 63 | 280 · 41 |

## Reading it

- **`glm-5.3-flash` is the best arm and the fastest**: lowest latency, highest throughput,
  no late pieces, about two cents a game. It finished two of three games, both above the
  heuristic on the same seed (6,580 vs 5,320; 8,200 vs 6,760), and lost seed 1 early.
- **Latency no longer decides these games.** Every median is under two seconds against a
  piece that takes about fifteen to land, and no arm had more than 8 late pieces. The
  spread in score is placement quality.
- **Tails differ.** `mimo-v2.6-flash` and `glm-5.3` have occasional 13–15 s answers, each a
  lost piece. `kimi-k3` is the steadiest (worst 3.9 s) and the most expensive by far for a
  below-median score.
- **Three games per arm is a small sample**, and the per-game table shows how wide the
  spread is: `deepseek-v4.1-flash` ranges from 1,020 to 7,520. The ranking of the top two
  is consistent with their best games; below that, neighbours are not separable.

## What "off" means on this provider

The endpoint takes an undocumented `reasoning_effort`. Measured on real placement prompts
the same day:

- `"none"` answers in 1–2 s with zero reasoning tokens on `kimi-k3`, `minimax-m3`, both
  deepseeks, `nemotron-3-ultra-550b-a55b`, `mimo-v2.6-flash` and `hy4-preview`.
- `glm-5.3` rejects `"none"` (HTTP 400) and `glm-5.3-flash` ignores it. For both, `"low"`
  is the floor: 8 of 8 calls under 3 s. `"minimal"` is not a floor for `glm-5.3-flash`
  (10–40 s on 8 of 8 calls).
- Levels in between are honoured unevenly; several models think as long at `"low"` as at
  `"high"`. Only `off` was benchmarked.

`--efforts off` sends the right value per model (`hyperbolic_policy.EFFORT_OFF_BY_MODEL`).
This differs from the 2026-09-03 note in the README, where `glm-5.3`, `glm-5.3-flash`,
`minimax-m3` and `nemotron-3-ultra` ignored the flag as served through Ollama cloud: on
Hyperbolic all four can be turned off.

## Not in the table

- **Default thinking** (no `reasoning_effort`): every model deliberates 15–35 s a move and
  tops out at 10–18 pieces with a score near 0, level with the `no-input` control. Those
  games are recorded under arms named `…/features+live` and cost $0.42 in all. They
  confirm the README's standing rule; nothing else is learned from them.
- **`step-5-preview`**: the provider returned HTTP 503 (`upstream-unavailable`) on every
  call all session, so it has no valid row.
- **Three `glm-5.3-flash` games sent `"minimal"`** before the floor was measured. They are
  kept in `runs/` with an `EXCLUDED` marker and are not in the means above.
- **A six-lane race on seed 1** (heuristic plus five of these arms, `--race --watch`) ran
  the same day for the viewer; its lanes are contended and are not in this table. In it
  `glm-5.3` finished all 150 pieces for 6,460, against 1,940 in its serial seed-1 game —
  one more illustration of the per-game variance.

## Reproducing the table

The rows come from the recorded runs, not from one results file (there were six):

    uv run tetris-leaderboard --day 20261208 --seeds 1 2 3 --serial-only --match off

The same roll-up is the "ALL RECORDED GAMES, BY ARM" table in the viewer's BENCH tab.
