# 2026-12-09 — DeepSeek V4-Flash, self-hosted on a spot instance

The same open-weight model the hosted screen ran the day before
([`2026-12-08-hyperbolic-thinking-off.md`](2026-12-08-hyperbolic-thinking-off.md)), this
time served by us: weights pulled from Hugging Face onto a rented spot GPU node, vLLM in
front of them, and the benchmark on a laptop calling it through an SSH tunnel. The
question: does a model you host yourself on spot compute answer fast enough for live
play, and what does it take to get there?

Short answer: yes. It matched the hosted endpoint at the median and was steadier in the
tail, and the whole run, from rental request to termination, took 42 minutes.

## Setup

| | |
|---|---|
| Node | [Hyperbolic](https://hyperbolic.ai) spot VM, 8 × NVIDIA RTX PRO 6000 Blackwell (96 GB each), 244 vCPUs, 1.4 TB RAM, 7.5 TB scratch disk |
| Price | $10.32 an hour for the node, whatever the token count |
| Model | [`deepseek-ai/DeepSeek-V4-Flash-0731`](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731), MIT licence, 167 GB |
| Server | vLLM 0.35.0 (`vllm/vllm-openai`), tensor-parallel across 4 of the 8 cards |
| Arm | `selfhost/deepseek-v4-flash-0731/features/off+live+fixed` |

The node was rented, polled, and terminated through Hyperbolic's REST API
([reference](https://hyperbolic.ai/docs/llms.txt)); there is no CLI involved.

    # on the node
    docker run -d --runtime nvidia --gpus '"device=0,1,2,3"' --ipc=host \
        -p 127.0.0.1:8000:8000 -v /scratch/hf:/root/.cache/huggingface \
        vllm/vllm-openai:latest deepseek-ai/DeepSeek-V4-Flash-0731 \
        --served-model-name deepseek-v4-flash-0731 --trust-remote-code \
        --tensor-parallel-size 4 --kv-cache-dtype fp8 --max-model-len 16384

    # on the laptop
    ssh -N -L 18000:127.0.0.1:8000 -p <port> root@<node> &
    TETRIS_SELFHOST_URL=http://127.0.0.1:18000/v1 uv run tetris-bench \
        --models selfhost/deepseek-v4-flash-0731 --harnesses features \
        --efforts off --fixed-effort --seeds 0x01 0x02 0x03 --no-control --record

The server listens on the node's loopback only and is reached through the tunnel, so
nothing is exposed to the internet and no API key is needed.

## Screen

The reference screen from [`README.md`](README.md): 150 pieces, seeds 1 2 3, live gravity
at level 0, `features` harness, effort pinned off. The three seeds ran as three
`tetris-bench` processes at once against the one server.

Thinking off is `chat_template_kwargs: {"enable_thinking": false}` on this server
(the arm's default). Probed before any game: 0.4 s a call with it, and the model
deliberates inline without it.

## Result: latency

Latency was the reason for this run. The last attempt to move inference off the local
box, an H100 sandbox on Daytona in September, answered in 12 to 23 seconds a move with
thinking off in the games recorded on 2026-09-18, so live games ended after about six
pieces (setup: [README](../README.md#off-the-framework-a-daytona-gpu-host)). That was a different
model behind a different server (`gemma4` through Ollama and `pi`), so it is context and
not a like-for-like comparison. The like-for-like comparison is the same weights on a
hosted endpoint the day before:

| | self-hosted, spot | hosted (2026-12-08) |
|---|---|---|
| s/decision p50 | **0.6** | 0.7 |
| p90 | **0.8** | 1.5 |
| worst | **1.5** | 4.1 |
| late pieces | 2 | 4 |
| API errors | 0 | 0 |
| tok/s | 48.8 | 32.7 |
| race (mean) | 1,662 | 1,393 |
| score (mean) | 1,280 | 1,020 |
| best game | 2,280 | 1,460 |
| pieces (mean) | 76.3 | 74.7 |
| topped out | 3 of 3 | 3 of 3 |

Latency is seconds from sending a placement prompt to having the answer, measured on
the laptop, so it includes the SSH tunnel and the public internet. At 0.6 s a decision
the model answers well inside the time a piece takes to fall, which is what live play
needs: 2 pieces of 229 arrived late.

Per game (score, pieces placed):

| | seed 1 | seed 2 | seed 3 |
|---|---|---|---|
| self-hosted | 2,280 · 104 | 200 · 37 | 1,360 · 88 |
| hosted | 1,040 · 76 | 560 · 63 | 1,460 · 85 |

Reproduce the table from the recordings:

    uv run tetris-leaderboard --day 20261209
    uv run tetris-leaderboard --day 20261208 --seeds 1 2 3 --serial-only --match deepseek-v4-flash-0731

## Time to first move

| stage | elapsed since the rental request |
|---|---|
| instance running | 19 s |
| first SSH login | 22 s |
| weights on disk (167 GB) | 26.7 min |
| server image pulled (36.5 GB) | 28.7 min |
| server answering | 35.8 min |
| three games finished | about 41 min |
| node terminated | 42 min |

The node bill for the run was about $7.20. The benchmark reports `cost_usd` of 0 for a
`selfhost/` arm, because nothing is billed per token; the node-hours are the cost.

## Reading it

- **Latency is no obstacle.** A self-hosted open model on spot hardware answers a
  placement prompt in 0.6 s at the median, tunnel included, with three games sharing the
  server. The slowest call of the run was 1.5 s.
- **Play is the model's, not the host's.** Scores sit in the same range as the hosted
  run of the same weights, and every game topped out before 150 pieces in both. Three
  games a side is too few to read the score gap as real.
- **The compute is ready in seconds; the model is not.** The spot node was usable 22
  seconds after the request. Thirty-six minutes passed before the first move, and 29 of
  those were downloads.
- **The spot node was not reclaimed** in its 42 minutes. Spot carries a five-minute
  notice, so a run should be restartable: this one keeps every game's frames and events
  locally as it goes, and nothing of value lives on the node.

## Why host it yourself

- **You own the workload.** The model, its revision, the server version and its flags
  are pinned by you. The weights are a commit hash, so the arm measured today is the arm
  measured next month. A hosted endpoint can change underneath a benchmark.
- **You own the data.** Prompts and replies travel between your laptop and your node
  over SSH. Nothing is logged by a third party, and the recordings stay in `runs/`.
- **The price is flat.** An hour of node costs the same at one request a second or a
  thousand. Sweeps, retries and wide seed lists stop being a per-token decision. For a
  three-game screen a hosted endpoint is far cheaper (two cents the day before); the
  node wins when the volume is high or the model is not offered anywhere.
- **Any open-weight model is an arm.** If it is on Hugging Face and fits the cards, it
  can be benchmarked, served under the name you choose, without waiting for a provider
  to list it.
- **Spare capacity is yours to use.** This model needed four of the eight cards. The
  other four could have served a second model in the same hour for the same money.

## What would make it faster: keep the weights

Nearly all of the time to first move was moving 200 GB onto a fresh node. The node's
own disks are erased at termination, so every rental pays that again. A persistent
storage volume removes it:

1. First rental: download the weights and the server image onto a storage volume.
2. Every later rental: attach the volume and start the server. Time to first move drops
   to roughly the load time, about seven minutes here.

A volume is billed by its size for as long as it exists, so it pays off when the node
is started often. As a guide, 30 minutes of this node is about $5; a 256 GB volume at
Hyperbolic's `us-central-1` rate is about $14 a month, which is three or four starts.

Volumes were not used in this run. On Hyperbolic today they attach to bare-metal
rentals in specific regions, which did not include the VM used here, so treat this as
the next experiment and check region and machine type first.

The same split works for everything else a run needs. Small state (prompts, seeds,
scripts, an agent's memory) is prepared offline and copied in at start; results are
copied out before termination. Only the weights are too large to carry, and they are
what a volume is for.

## Caveats

- One run, three games. The latency figures are over about 230 decisions.
- The laptop reached the server through an SSH tunnel across the public internet; a
  client in the same region would see less.
- vLLM's support for this model is new. This run avoided speculative decoding and used
  the released image as is.
