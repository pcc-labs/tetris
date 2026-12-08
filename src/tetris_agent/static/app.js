/* GRAMBOY bench viewer: LIVE (ws) and REPLAY (cartridges over runs/). */

const $ = (id) => document.getElementById(id);
const canvas = $("screen");
const ctx = canvas.getContext("2d");
ctx.imageSmoothingEnabled = false;

const state = {
  mode: "live",          // "live" | "race" | "replay" | "bench"
  ws: null,
  run: null,             // loaded run detail
  frame: 0,
  playing: false,
  speed: 1,
  timer: null,
  playMode: false,       // a tetris-play session is live; keyboard is the controller
  inputWs: null,
  armMax: 0,          // pieces in the arm now streaming (banner progress)
  hud: { score: 0, lines: 0, level: 0, piece: 0, holes: 0, misexec: 0 },
  deck: {              // LABEL mode: the decisions of one run, one at a time
    runId: null,
    decisions: [],
    index: 0,
    jev: null,         // { questions, groups, setup } from /api/jev/questions
    answers: null,     // Jev's answers for the current decision
    prevAnswers: null, // ...and for the previous one, so moved rows can flash
    asking: null,      // AbortController of the request in flight
    timer: null,
  },
  // A race streams one arm per slot. Every producer stamps its slot; anything
  // without one is slot 0, which is the single-screen LIVE tab — so one map
  // serves both layouts and old producers need no changes.
  slots: new Map(),
};

const blankHud = () => ({ score: 0, lines: 0, level: 0, piece: 0, holes: 0, misexec: 0 });

function slotState(slot) {
  if (!state.slots.has(slot)) {
    state.slots.set(slot, { hud: blankHud(), armMax: 0, model: "", sub: "", status: "", statusCls: "" });
  }
  return state.slots.get(slot);
}

/* ── HUD ── */
function pad(n, w) { return String(n).padStart(w, "0"); }
function renderHud() {
  const h = slotState(0).hud;
  $("r-score").textContent = pad(h.score, 6);
  $("r-lines").textContent = pad(h.lines, 4);
  $("r-level").textContent = pad(h.level, 2);
  $("r-piece").textContent = pad(h.piece, 4);
  $("r-holes").textContent = pad(h.holes, 2);
  $("r-misexec").textContent = pad(h.misexec, 2);
}

function tick(msg, cls) {
  const li = document.createElement("li");
  if (cls) li.className = cls;
  const turn = document.createElement("span");
  turn.className = "t";
  turn.textContent = `t${msg.turn ?? 0}`;
  li.appendChild(turn);
  li.appendChild(document.createTextNode(msg.text));
  const ticker = $("ticker");
  ticker.prepend(li);
  while (ticker.children.length > 40) ticker.lastChild.remove();
}

// `solo` is the single-screen surface: the big Game Boy plus the telemetry
// panel's ticker and banner. In RACE mode nothing is solo — every slot,
// including 0, is one tile in the grid.
// `live` marks an event arriving off the wire. A replayed run carries its own
// session-start, and only the live one may seize the tiles back — otherwise a
// replay tears itself down on its first frame.
function applyEvent(e, slot = 0, live = false) {
  const d = e.data || {};
  const s = slotState(slot);
  const solo = state.mode !== "race" && slot === 0;
  const say = (text, cls) => { if (solo) tick({ turn: e.turn ?? 0, text }, cls); };
  switch (e.event_type) {
    case "piece_spawn":
      s.hud.piece = e.turn;
      say(`spawn ${d.piece} (next ${d.next_piece})`);
      if (solo && s.armMax) $("arm-progress").textContent = `piece ${e.turn}/${s.armMax}`;
      setStatus(slot, "THINKING…", "think");
      break;
    case "placement_decision": {
      say(`plan rot=${d.rotation} col=${d.col}`);
      if (d.reason) say(`“${d.reason}”`, "reason");
      const secs = d.latency_ms != null ? ` in ${(d.latency_ms / 1000).toFixed(1)}s` : "";
      if (d.late) setStatus(slot, `TOO SLOW${secs} — dropped`, "late");
      else setStatus(slot, `placed${secs}`, "ok");
      break;
    }
    case "piece_locked":
      s.hud.lines += d.lines_delta || 0;
      s.hud.holes = d.holes ?? s.hud.holes;
      s.hud.misexec += d.misexec || 0;
      if (d.score) s.hud.score = d.score;
      s.hud.level = Math.floor(s.hud.lines / 10);
      if (d.lines_delta) say(`LINE CLEAR ×${d.lines_delta}`, "warn");
      break;
    case "stuck":
      say(`STUCK: ${d.detail}`, "bad");
      break;
    case "game_over":
      say(`game over — score ${d.fitness?.score}`, "bad");
      break;
    case "session":
      say(`session ${d.phase}${d.policy ? ` — ${d.policy}` : ""}`);
      if (d.phase === "start") {
        // Only a race owns the RACE grid. A lone live session — tetris-play,
        // or a bare --live agent — belongs to the LIVE tab and must not evict
        // the race the grid is showing.
        // A producer only stamps a slot above 0 when it is racing, so that
        // counts too: a lane must not vanish because its event lacks the field.
        s.isRace = d.lane != null || slot > 0;
        if (live && s.isRace && state.mode === "race") stopRaceReplay();
        s.hud = blankHud();
        s.armMax = d.max_pieces || 0;
        s.model = d.model || d.policy || "";
        s.arm = d.arm || s.model;     // full identity, matching the leaderboard row
        s.runId = d.run_id || null;   // where this lane's frames land, for REPLAY
        // Harness and effort first: in a four-model race they are what tells
        // two lanes of the same model apart, and the demo has to be callable
        // out loud from across a room.
        s.sub = [
          d.harness,
          d.effort && `effort ${d.effort}`,
          d.host && `on ${d.host}`,   // which box answered; absent for a solver
          d.mode,
          d.seed != null && `seed ${d.seed}`,
        ].filter(Boolean).join(" · ");
        s.status = "";
        s.statusCls = "";
        if (solo) { setArm(d.policy); showArmBanner(d); }
      }
      if (solo && d.fitness?.policy?.cost_usd) {
        say(`cost $${d.fitness.policy.cost_usd.toFixed(4)}`, "warn");
      }
      if (d.phase === "end" && d.fitness) {
        setStatus(slot, `DONE — score ${d.fitness.score ?? 0}`, "ok");
        // A run that just ended is a new recording: list it without a reload.
        // Delayed, because the results file is written after the last lane ends.
        if (live && state.mode === "race") setTimeout(loadCompareList, 4000);
      }
      // A browser-play session hands the keyboard to the viewer.
      if (solo && d.phase === "start" && d.surface === "browser") setPlayMode(true);
      if (solo && d.phase === "end") setPlayMode(false);
      break;
  }
  if (state.mode === "race") { if (s.isRace && (!replay.picked || slot >= COMPARE_SLOT)) renderTile(slot); }
  else if (slot === 0) renderHud();
}

// The bezel caption is the only always-visible spot that names the player, and
// it used to hard-code "SELF-HEALING AGENT" — wrong for every model arm, and
// wrong for human play. The arm arrives on session start and stays pinned; the
// event-bus line scrolls away after a few pieces.
const IDLE_CAPTION = "DOT MATRIX · SELF-HEALING AGENT";

function setArm(policy) {
  $("bezel-caption").textContent = policy ? `DOT MATRIX · ${policy.toUpperCase()}` : IDLE_CAPTION;
}

function resetHud() {
  slotState(0).hud = blankHud();
  $("ticker").replaceChildren();
  renderHud();
}

/* ── arm banner: who is playing right now ── */
function setArmStatus(text, cls) {
  const el = $("arm-status");
  el.textContent = text;
  el.className = `arm-status${cls ? ` ${cls}` : ""}`;
}

// Status goes to whichever surface is showing this slot.
function setStatus(slot, text, cls) {
  const s = slotState(slot);
  s.status = text;
  s.statusCls = cls || "";
  // While picked runs own the grid, a race still streaming must not grow
  // tiles back into it.
  if (state.mode === "race") { if (!replay.picked || slot >= COMPARE_SLOT) renderTile(slot); }
  else if (slot === 0) setArmStatus(text, cls);
}

function showArmBanner(d) {
  // Benchmark arms announce their identity on session start; human play and
  // bare agent sessions don't, and keep the plain telemetry layout.
  if (!d.model) return;
  const s = slotState(0);
  resetHud();
  $("arm-model").textContent = s.model;
  $("arm-sub").textContent = s.sub;
  $("arm-progress").textContent = s.armMax ? `piece 0/${s.armMax}` : "";
  setArmStatus("");
  $("arm-banner").classList.remove("hidden");
}

/* ── screen ── */
function drawDataUrl(url, slot = 0) {
  // Kept so a tab switch can repaint the tile it just rebuilt: a lane that has
  // finished sends no more frames, and would otherwise sit blank forever.
  slotState(slot).lastFrame = url;
  if (state.mode === "race") {
    // Race lanes only, and never over a running replay.
    // ...nor over picked runs: a race still streaming keeps its latest frame
    // for when the grid is handed back (CLEAR), but must not draw into it.
    if (slotState(slot).isRace && !replay.playing && !replay.picked) paintTile(slot, url);
    return;
  }
  if (slot !== 0) return;  // a race streaming past the single-screen tab
  const img = new Image();
  img.onload = () => { ctx.drawImage(img, 0, 0, 160, 144); };
  img.src = url;
  $("lcd-notice").classList.add("hidden");
}

/* ── RACE mode: one tile per slot ── */
// Tiles are built on demand, in slot order, so the grid fills left-to-right
// however the lanes happen to announce themselves.
function raceTile(slot) {
  const grid = $("race-grid");
  let tile = state.slots.get(slot)?.tile;
  if (tile) return tile;

  const el = document.createElement("div");
  el.className = "race-tile";
  el.dataset.slot = slot;
  el.innerHTML = `
    <div class="race-arm"></div>
    <div class="race-sub"></div>
    <div class="race-lcd"><canvas width="160" height="144"></canvas></div>
    <div class="race-readouts">
      <div><label>SCORE</label><output class="r-score">000000</output></div>
      <div><label>LINES</label><output class="r-lines">0000</output></div>
      <div><label>PIECE</label><output class="r-piece">0</output></div>
    </div>
    <div class="race-status arm-status"></div>`;

  const canvas = el.querySelector("canvas");
  const ctx2 = canvas.getContext("2d");
  ctx2.imageSmoothingEnabled = false;
  tile = {
    el, ctx: ctx2,
    arm: el.querySelector(".race-arm"),
    sub: el.querySelector(".race-sub"),
    score: el.querySelector(".r-score"),
    lines: el.querySelector(".r-lines"),
    piece: el.querySelector(".r-piece"),
    status: el.querySelector(".race-status"),
  };
  slotState(slot).tile = tile;

  // Keep the DOM in slot order regardless of arrival order.
  const after = [...grid.children].find((c) => Number(c.dataset.slot) > slot);
  grid.insertBefore(el, after || null);
  $("race-empty").classList.add("hidden");
  $("race-deck").classList.remove("hidden");
  layoutRaceGrid();
  return tile;
}

// The grid takes its shape from however many lanes actually raced: three
// models go three across, four fall back to a 2x2. CSS keys off the count so
// the narrow-screen media query can still override it.
function layoutRaceGrid() {
  const grid = $("race-grid");
  grid.dataset.lanes = grid.children.length;
}

function paintTile(slot, url) {
  const tile = raceTile(slot);
  const img = new Image();
  img.onload = () => { tile.ctx.drawImage(img, 0, 0, 160, 144); };
  img.src = url;
}

function renderTile(slot) {
  const s = slotState(slot);
  const t = raceTile(slot);
  t.arm.textContent = s.model || `lane ${slot + 1}`;
  t.el.title = s.arm || s.model || "";   // full arm name on hover
  t.sub.textContent = s.sub;
  t.score.textContent = pad(s.hud.score, 6);
  t.lines.textContent = pad(s.hud.lines, 4);
  t.piece.textContent = s.armMax ? `${s.hud.piece}/${s.armMax}` : String(s.hud.piece);
  t.status.textContent = s.status;
  t.status.className = `race-status arm-status${s.statusCls ? ` ${s.statusCls}` : ""}`;
}

/* ── RACE replay: all four lanes scrubbing on one timeline ── */
// Lanes share a seed, and frames are captured on the same cadence in real
// time, so one index reads as one moment across the grid. A lane that topped
// out early holds on its last frame while the others play on — which is
// exactly what it looked like live.
const replay = {
  frames: new Map(), events: new Map(),
  index: 0, max: 0, playing: false, speed: 1, timer: null,
  // COMPARE: runs picked off the shelf rather than lanes of one race. They
  // take slots from COMPARE_SLOT up, so a live race's lanes are never reused.
  picked: null,        // [{ run_id, label, sub }] or null
  sync: "frame",       // what one timeline step means: "frame" | "piece" | "clock"
  keys: new Map(),     // slot -> one number per frame, in the current sync's unit
};
const COMPARE_SLOT = 100;
const SYNCS = ["piece", "clock", "frame"];

// Lanes to replay: the ones this tab watched, or — after a reload, or in a tab
// that never saw the race — the last recorded race on disk.
async function raceLanes() {
  if (replay.picked) {
    return replay.picked.map((run, i) => {
      const s = slotState(COMPARE_SLOT + i);
      s.isRace = true;
      s.model = run.label;
      s.arm = run.label;
      s.sub = run.sub;
      return [COMPARE_SLOT + i, run.run_id];
    });
  }
  const live = [...state.slots.entries()].filter(([, s]) => s.runId);
  if (live.length) return live.map(([slot, s]) => [slot, s.runId]);

  const races = (await (await fetch("/api/benchmarks")).json()).filter((r) => r.race && r.lane_runs?.length);
  if (!races.length) return [];
  races[0].lane_runs.forEach((lane, i) => {
    const s = slotState(i);
    s.isRace = true;
    s.model = lane.arm;   // the full arm identity, until the run's own events refine it
    s.sub = "recorded race";
  });
  return races[0].lane_runs.map((lane, i) => [i, lane.run_id]);
}

// `quiet`: an automatic restore on entering the tab, which must leave the
// empty-state message alone when there is genuinely nothing to show.
async function loadRaceReplay({ quiet = false } = {}) {
  if (!quiet) raceNote("loading…");
  const lanes = await raceLanes();
  if (!lanes.length) {
    if (!quiet) raceNote("nothing recorded — re-run the race with --record");
    return;
  }
  $("race-empty").classList.add("hidden");
  $("race-deck").classList.remove("hidden");
  replay.frames.clear();
  replay.events.clear();
  await Promise.all(lanes.map(async ([slot, runId]) => {
    const run = await (await fetch(`/api/runs/${runId}`)).json();
    if (run.frames?.length) replay.frames.set(slot, run.frames);
    replay.events.set(slot, run.events || []);
    renderTile(slot);  // a replay-only tab has no tile for this lane yet
  }));

  if (!replay.frames.size) {
    // The run exists but holds no frames: it was recorded for grading only.
    raceNote("this race kept no frames — re-run it with --record");
    return;
  }
  replay.index = 0;
  setRaceSync(replay.sync);
  setRacePlaying(true);
}

// One key per frame, in the unit the timeline steps through. A lane shows the
// last frame whose key has been reached, so a lane that is behind — slower to
// place the same piece, or already topped out — simply holds where it is.
//   frame: the recording's own order (what a race replay always did).
//   piece: the piece number. Step k is "every lane after its k-th piece", which
//          is the like-for-like view when the runs share a seed.
//   clock: seconds since that run's first event, so a slow arm visibly trails.
function frameKeys(frames, events, sync) {
  if (sync === "frame") return frames.map((_, j) => j);
  const turns = frames.map(turnOfFrame);
  if (sync === "piece") return turns.map((t) => Math.max(0, t - 1));
  // Frames carry no timestamp, but each one is written right after an event of
  // its turn: the first after the spawn, the last after the lock.
  const at = (e) => Date.parse(e.occurred_at) / 1000;
  const start = events.length ? at(events[0]) : 0;
  const spawn = new Map(), lock = new Map();
  for (const e of events) {
    if (e.event_type === "piece_spawn") spawn.set(e.turn, at(e) - start);
    else if (e.event_type === "piece_locked") lock.set(e.turn, at(e) - start);
  }
  let last = 0;
  return turns.map((t, j) => {
    const closes = turns[j + 1] !== t;   // the last frame of its turn
    const secs = (closes ? lock.get(t) : spawn.get(t)) ?? spawn.get(t) ?? last;
    last = Math.max(last, Number.isFinite(secs) ? secs : last);
    return last;
  });
}

function setRaceSync(sync) {
  replay.sync = sync;
  replay.keys.clear();
  let max = 0;
  for (const [slot, frames] of replay.frames) {
    const keys = frameKeys(frames, replay.events.get(slot) || [], sync);
    replay.keys.set(slot, keys);
    max = Math.max(max, Math.ceil(keys[keys.length - 1] ?? 0) + 1);
  }
  replay.max = max;
  $("race-sync").textContent = `SYNC: ${sync.toUpperCase()}`;
  $("race-scrub").max = Math.max(0, max - 1);
  const unit = { frame: "frames", piece: "pieces", clock: "seconds" }[sync];
  raceNote(`${replay.frames.size} ${replay.picked ? "runs" : "lanes"} · ${max} ${unit}`);
  if (max) showRaceFrame(Math.min(replay.index, max - 1));
}

function racePosition() {
  const i = replay.index;
  if (replay.sync === "clock") {
    const mmss = (n) => `${Math.floor(n / 60)}:${String(n % 60).padStart(2, "0")}`;
    return `${mmss(i)} / ${mmss(replay.max - 1)}`;
  }
  return `${replay.sync === "piece" ? "piece " : ""}${i + 1}/${replay.max}`;
}

function showRaceFrame(i) {
  replay.index = Math.max(0, Math.min(i, replay.max - 1));
  for (const [slot, frames] of replay.frames) {
    // Clamp, don't blank: a finished lane keeps its final board on screen.
    const keys = replay.keys.get(slot) || [];
    let j = 0;
    while (j + 1 < frames.length && keys[j + 1] <= replay.index) j++;
    const frame = frames[j];
    paintTile(slot, frame);
    // Rebuild this lane's readouts from its own events, the way the
    // single-screen REPLAY does — the frame name carries the turn it belongs
    // to, and the readouts are meaningless frozen at zero.
    const events = replay.events.get(slot);
    if (!events?.length) continue;
    const turn = turnOfFrame(frame);
    const s = slotState(slot);
    s.hud = blankHud();
    for (const e of events) {
      if ((e.turn ?? 0) <= turn) applyEvent(e, slot);
    }
    if (replay.picked) {
      // A picked run's own session event knows nothing of this grid: it says
      // "not a race lane" and rewrites the caption. Put the lane's back.
      const run = replay.picked[slot - COMPARE_SLOT];
      s.isRace = true;
      s.model = run.label;
      s.sub = run.sub;
      renderTile(slot);
    }
  }
  $("race-scrub").value = replay.index;
  $("race-pos").textContent = racePosition();
}

function setRacePlaying(playing) {
  replay.playing = playing;
  $("race-play").textContent = playing ? "❚❚" : "▶";
  clearInterval(replay.timer);
  if (!playing) return;
  replay.timer = setInterval(() => {
    if (replay.index >= replay.max - 1) { setRacePlaying(false); return; }
    showRaceFrame(replay.index + 1);
    // A piece is a bigger step than a frame; give the eye time to compare boards.
  }, (replay.sync === "piece" ? 500 : 200) / replay.speed);
}

function raceNote(text) { $("race-deck-note").textContent = text; }

// A live race outranks a replay: the tiles go back to the wire, and whatever
// was loaded is dropped so REPLAY reloads the race now being run.
function stopRaceReplay() {
  if (!replay.max && !replay.playing && !replay.picked) return;
  setRacePlaying(false);
  replay.frames.clear();
  replay.events.clear();
  replay.keys.clear();
  replay.max = 0;
  replay.index = 0;
  $("race-scrub").max = 0;
  $("race-pos").textContent = "0/0";
  raceNote("live");
  if (replay.picked) {
    // The grid was showing picked runs; hand it back to the race now starting.
    replay.picked = null;
    replay.sync = "frame";
    $("race-sync").textContent = "SYNC: FRAME";
    buildRaceGrid();
  }
}

function cycleRaceSpeed() {
  replay.speed = replay.speed >= 4 ? 1 : replay.speed * 2;
  $("race-speed").textContent = `${replay.speed}×`;
  if (replay.playing) setRacePlaying(true);
}

function buildRaceGrid() {
  $("race-grid").replaceChildren();
  for (const s of state.slots.values()) delete s.tile;
  // Only lanes that actually announced themselves: slot 0 exists from the
  // moment the HUD first renders, and an empty grid should say so rather than
  // show a phantom tile.
  const slots = [...state.slots.entries()]
    .filter(([slot, s]) => (replay.picked
      ? slot >= COMPARE_SLOT && slot < COMPARE_SLOT + replay.picked.length
      : s.isRace && slot < COMPARE_SLOT))
    .map(([slot]) => slot)
    .sort((a, b) => a - b);
  for (const slot of slots) {
    renderTile(slot);
    const last = state.slots.get(slot).lastFrame;
    if (last) paintTile(slot, last);
  }
  $("race-empty").classList.toggle("hidden", slots.length > 0);
  $("race-deck").classList.toggle("hidden", slots.length === 0);
  // A refresh must not leave the tab staring at an empty panel: with nothing
  // streaming, fall straight back to the last recorded race and play it.
  if (!slots.length) loadRaceReplay({ quiet: true });
  loadCompareList();
}

/* ── COMPARE: pick any recorded runs and replay them as lanes ── */
// A benchmark is one arm at a time, so its runs never shared a screen. Runs on
// the same seed drew the same pieces, though, which is all a side-by-side
// needs: the picker lists every run that kept frames, and the seed chips narrow
// it to games that are actually comparable.
const compare = { runs: [], seed: null, filter: "", picked: [] };
const COMPARE_MAX = 6;

// Every recorded race, newest first and dated, so an older one is one click
// away and so is getting back to the latest.
async function loadRaceList() {
  const races = (await (await fetch("/api/benchmarks")).json()).filter((r) => r.race && r.lane_runs?.length);
  compare.races = races;
  const pick = $("race-pick");
  const keep = pick.value;
  pick.replaceChildren(new Option("RECORDED RACES…", ""));
  races.forEach((race, i) => {
    const when = (race.recorded_at || race.id).slice(0, 16).replace("T", " ");
    const who = race.lane_runs.map((l) => l.arm.split("/").slice(0, 2).join("/")).join(", ");
    pick.add(new Option(`${when}${i === 0 ? " (latest)" : ""} · ${race.lane_runs.length} lanes · ${who}`, race.id));
  });
  // Single runs are races too, once they share a seed: one entry per seed
  // lines up the best recorded run of each arm, so a model benchmarked alone
  // can be watched against the rest without paying to run anything again.
  const group = document.createElement("optgroup");
  group.label = "COMBINED FROM SINGLE RUNS";
  for (const seed of [...new Set(compare.runs.map((r) => r.seed).filter((v) => v != null))].sort((a, b) => a - b)) {
    const best = bestPerArm(seed);
    if (best.length < 2) continue;
    const who = best.slice(0, COMPARE_MAX).map((r) => (r.label || "").split("/").slice(0, 2).join("/")).join(", ");
    group.appendChild(new Option(`seed ${seed} · top ${Math.min(best.length, COMPARE_MAX)} of ${best.length} arms · ${who}`, `seed:${seed}`));
  }
  if (group.children.length) pick.add(group);
  if ([...pick.options].some((o) => o.value === keep)) pick.value = keep;
}

// The best-scoring recorded run of each arm on one seed, best arm first.
function bestPerArm(seed) {
  const best = new Map();
  for (const run of compare.runs) {
    if (run.seed !== seed || run.excluded) continue;
    const key = run.label || run.run_id;
    const score = run.fitness?.score ?? 0;
    if (!best.has(key) || score > (best.get(key).fitness?.score ?? 0)) best.set(key, run);
  }
  return [...best.values()].sort((a, b) => (b.fitness?.score ?? 0) - (a.fitness?.score ?? 0));
}

function pickRace(id) {
  if (id.startsWith("seed:")) {
    const seed = Number(id.slice(5));
    compare.picked = bestPerArm(seed).slice(0, COMPARE_MAX).map((r) => r.run_id);
    compare.seed = seed;
    compare.filter = "";
    $("compare-filter").value = "";
    renderCompare();
    startCompare();
    return;
  }
  const race = (compare.races || []).find((r) => r.id === id);
  if (!race) return;
  const kept = race.lane_runs.filter((l) => compare.runs.some((r) => r.run_id === l.run_id));
  compare.picked = kept.map((l) => l.run_id).slice(0, COMPARE_MAX);
  compare.seed = null;
  compare.filter = "";
  $("compare-filter").value = "";
  renderCompare();
  if (compare.picked.length) startCompare();
  else $("compare-note").textContent = "that race kept no frames — it was run without --record";
}

async function loadCompareList() {
  const runs = await (await fetch("/api/runs")).json();
  compare.runs = runs.filter((r) => r.frame_count > 0);
  loadRaceList();
  const known = new Set(compare.runs.map((r) => r.run_id));
  compare.picked = compare.picked.filter((id) => known.has(id));
  renderCompare();
}

function renderCompare() {
  const seeds = [...new Set(compare.runs.map((r) => r.seed).filter((s) => s != null))].sort((a, b) => a - b);
  const chips = $("compare-seeds");
  chips.replaceChildren();
  for (const seed of [null, ...seeds]) {
    const chip = document.createElement("button");
    chip.className = `seed-chip${compare.seed === seed ? " on" : ""}`;
    chip.textContent = seed == null ? "ALL SEEDS" : `SEED ${seed}`;
    chip.onclick = () => { compare.seed = seed; renderCompare(); };
    chips.appendChild(chip);
  }

  const list = $("compare-list");
  list.replaceChildren();
  if (!compare.runs.length) {
    const li = document.createElement("li");
    li.className = "empty";
    li.innerHTML = "no run has kept its frames yet — add <code>--record</code> to a <code>tetris-bench</code> run";
    list.appendChild(li);
  } else {
    const head = document.createElement("li");
    head.className = "head";
    head.innerHTML = "<span></span><span>ARM</span><span class=\"num\">SEED</span><span class=\"num\">PIECES</span><span class=\"num\">SCORE</span><span class=\"num\" title=\"median seconds per decision\">S/DEC</span><span class=\"num\" title=\"slowest decision, seconds\">WORST</span><span class=\"num\" title=\"pieces that landed before the answer\">LATE</span><span class=\"num\">COST $</span><span class=\"num\">RECORDED</span>";
    list.appendChild(head);
  }
  const needle = compare.filter.trim().toLowerCase();
  for (const run of compare.runs) {
    if (compare.seed != null && run.seed !== compare.seed) continue;
    if (needle && !(run.label || run.run_id).toLowerCase().includes(needle)) continue;
    const order = compare.picked.indexOf(run.run_id);
    const li = document.createElement("li");
    if (order >= 0) li.classList.add("picked");
    const cell = (cls, text) => {
      const span = document.createElement("span");
      span.className = cls;
      span.textContent = text;
      return span;
    };
    const f = run.fitness || {};
    const sp = run.speed || {};
    li.append(
      cell("box", order >= 0 ? String(order + 1) : "·"),
      cell("arm", run.label || run.run_id),
      cell("num", run.seed ?? "—"),
      cell("num", `${f.pieces_placed ?? "—"}${f.topped_out ? " ✕" : ""}`),
      cell("num", f.score ?? 0),
      cell("num", sp.p50_s != null ? sp.p50_s.toFixed(1) : "—"),
      cell("num", sp.max_s != null ? sp.max_s.toFixed(1) : "—"),
      cell("num", sp.decisions ? sp.late : "—"),
      cell("num", f.policy?.cost_usd ? f.policy.cost_usd.toFixed(3) : "—"),
      cell("num", (run.recorded_at || "").slice(5, 16).replace("T", " ")),
    );
    if (run.excluded) li.classList.add("excluded");
    li.title = `${run.run_id}${f.topped_out ? " — topped out" : ""}`
      + (run.excluded ? ` — left out of the tables: ${run.excluded}` : "");
    li.onclick = () => toggleCompare(run.run_id);
    list.appendChild(li);
  }
  const n = compare.picked.length;
  $("compare-go").disabled = n === 0;
  $("compare-go").textContent = n ? `REPLAY SELECTED (${n})` : "REPLAY SELECTED";
  const picked = compare.picked.map((id) => compare.runs.find((r) => r.run_id === id));
  const mixed = new Set(picked.map((r) => r?.seed)).size > 1;
  $("compare-note").textContent = mixed
    ? "these runs are on different seeds — they did not draw the same pieces"
    : `pick up to ${COMPARE_MAX} recorded runs and replay them side by side`;
}

function toggleCompare(runId) {
  const at = compare.picked.indexOf(runId);
  if (at >= 0) compare.picked.splice(at, 1);
  else if (compare.picked.length < COMPARE_MAX) compare.picked.push(runId);
  renderCompare();
}

function runCaption(run) {
  const f = run.fitness || {};
  const sp = run.speed || {};
  return [
    run.seed != null && `seed ${run.seed}`,
    run.mode,
    f.pieces_placed != null && `${f.pieces_placed} pieces`,
    `final ${f.score ?? 0}`,
    f.topped_out && "topped out",
    // How it felt to play against the clock, and what the game cost.
    sp.p50_s != null && `${sp.p50_s.toFixed(1)}s/decision (worst ${sp.max_s.toFixed(1)}s)`,
    sp.decisions && `${sp.late} late`,
    f.policy?.cost_usd && `$${f.policy.cost_usd.toFixed(3)}`,
  ].filter(Boolean).join(" · ");
}

async function startCompare() {
  if (!compare.picked.length) return;
  setRacePlaying(false);
  replay.picked = compare.picked.map((id) => {
    const run = compare.runs.find((r) => r.run_id === id);
    return { run_id: id, label: run.label || id, sub: runCaption(run) };
  });
  // Piece-for-piece is the fair default for runs that never shared a clock.
  replay.sync = "piece";
  replay.index = 0;
  for (const slot of [...state.slots.keys()]) if (slot >= COMPARE_SLOT) state.slots.delete(slot);
  $("race-grid").replaceChildren();
  for (const s of state.slots.values()) delete s.tile;
  await loadRaceReplay();
  $("race-grid").scrollIntoView({ behavior: "smooth", block: "start" });
}

function clearCompare() {
  compare.picked = [];
  $("race-pick").value = "";
  renderCompare();
  if (!replay.picked) return;
  setRacePlaying(false);
  replay.picked = null;
  replay.frames.clear();
  replay.events.clear();
  replay.keys.clear();
  replay.max = 0;
  replay.index = 0;
  replay.sync = "frame";
  $("race-sync").textContent = "SYNC: FRAME";
  buildRaceGrid();
}

/* ── LIVE mode ── */
function connectLive() {
  if (state.ws) return;
  const ws = new WebSocket(`ws://${location.host}/ws/live`);
  state.ws = ws;
  ws.onopen = () => { $("ws-status").textContent = "ws: connected"; };
  ws.onclose = () => {
    $("ws-status").textContent = "ws: disconnected";
    $("power-led").classList.remove("on");
    $("feed-state").textContent = "IDLE";
    $("feed-state").classList.remove("live");
    state.ws = null;
    setArm(null);
    setPlayMode(false);
    if (state.mode === "live") setTimeout(connectLive, 1500);
  };
  ws.onmessage = (evt) => {
    if (state.mode !== "live" && state.mode !== "race") return;
    const msg = JSON.parse(evt.data);
    const slot = msg.slot ?? 0;  // producers predating slots are the single screen
    $("power-led").classList.add("on");
    $("feed-state").textContent = "LIVE";
    $("feed-state").classList.add("live");
    if (msg.type === "frame") drawDataUrl(`data:image/png;base64,${msg.png}`, slot);
    else if (msg.type === "event") applyEvent(msg.event, slot, true);
    else if (msg.type === "play_session") setPlayMode(true);  // continuous announce; late tabs arm too
  };
}

/* ── browser play: keyboard → /ws/input ── */
// Arrows move/soft-drop, up-arrow or a/s rotate, space starts the session and
// hard-drops in play (the backend synthesizes the drop — the Game Boy has
// none). The Game Boy ignores d-pad up in play, so ↑ maps to the A button —
// the rotate key every modern Tetris player reaches for.
// Press/release pairs, so the Game Boy's own DAS applies to held arrows.
const KEYMAP = {
  ArrowLeft: "left", ArrowRight: "right", ArrowDown: "down",
  ArrowUp: "a", a: "a", A: "a", s: "b", S: "b",
  Enter: "start", " ": "hard_drop",
};

// Keys are ALWAYS captured and sent in live mode — arming must never depend
// on having caught a session-start broadcast (a tab opened after tetris-play
// launches would stay deaf forever). playMode only drives the indicator.
function connectInput() {
  if (state.inputWs) return;
  const ws = new WebSocket(`ws://${location.host}/ws/input`);
  ws.onclose = () => {
    state.inputWs = null;
    if (state.mode === "live") setTimeout(connectInput, 1500);
  };
  state.inputWs = ws;
}

function setPlayMode(on) {
  if (on === state.playMode) return;
  state.playMode = on;
  $("feed-state").textContent = on ? "PLAYING" : (state.ws ? "LIVE" : "IDLE");
  $("feed-state").classList.toggle("playing", on);
}

function sendInput(button, action) {
  const ws = state.inputWs;
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify({ type: "input", button, action }));
  }
}

window.addEventListener("keydown", (e) => {
  const button = KEYMAP[e.key];
  if (state.mode !== "live" || !button) return;
  e.preventDefault();
  if (!e.repeat) sendInput(button, "press");  // held keys: the GB does its own DAS
});

window.addEventListener("keyup", (e) => {
  const button = KEYMAP[e.key];
  if (state.mode !== "live" || !button) return;
  e.preventDefault();
  sendInput(button, "release");
});

/* ── REPLAY mode ── */
async function loadShelf() {
  const runs = await (await fetch("/api/runs")).json();
  const shelf = $("carts");
  shelf.replaceChildren();
  for (const run of runs) {
    const cart = document.createElement("button");
    cart.className = "cart";
    cart.dataset.runId = run.run_id;
    const label = document.createElement("span");
    label.className = "cart-label";
    label.textContent = run.label || run.run_id;
    const meta = document.createElement("span");
    meta.className = "cart-meta";
    meta.innerHTML = `<span>${run.fitness.lines ?? 0} lines · <b>${run.fitness.score ?? 0}</b></span><span>${run.frame_count}f</span>`;
    cart.append(label, meta);
    cart.onclick = () => (state.mode === "label" ? loadDeck(run.run_id) : insertCart(run.run_id));
    shelf.appendChild(cart);
  }
  if (!runs.length) shelf.textContent = "no recorded runs yet — play one with recording on";
}

async function insertCart(runId) {
  document.querySelectorAll(".cart").forEach((c) => c.classList.toggle("inserted", c.dataset.runId === runId));
  state.run = await (await fetch(`/api/runs/${runId}`)).json();
  state.frame = 0;
  resetHud();
  $("t-scrub").max = Math.max(0, state.run.frames.length - 1);
  showFrame(0);
  setPlaying(true);
}

function turnOfFrame(name) {
  const m = name.match(/-t(\d+)\.png$/);
  return m ? parseInt(m[1], 10) : 0;
}

function showFrame(i) {
  if (!state.run || !state.run.frames.length) return;
  state.frame = Math.max(0, Math.min(i, state.run.frames.length - 1));
  drawDataUrl(state.run.frames[state.frame]);
  $("t-scrub").value = state.frame;
  $("t-frame").textContent = `${state.frame + 1}/${state.run.frames.length}`;
  // Rebuild HUD from events up to this frame's turn.
  const turn = turnOfFrame(state.run.frames[state.frame]);
  resetHud();
  for (const e of state.run.events) {
    if ((e.turn ?? 0) <= turn) applyEvent(e);
  }
}

function setPlaying(playing) {
  state.playing = playing;
  $("t-play").textContent = playing ? "❚❚" : "▶";
  clearInterval(state.timer);
  if (playing) {
    state.timer = setInterval(() => {
      if (state.frame >= state.run.frames.length - 1) { setPlaying(false); return; }
      showFrame(state.frame + 1);
    }, 300 / state.speed);
  }
}

function cycleSpeed() {
  state.speed = state.speed >= 4 ? 1 : state.speed * 2;
  $("t-speed").textContent = `${state.speed}×`;
  if (state.playing) setPlaying(true);
}

/* ── BENCH mode ── */
const BENCH_COLS = [
  ["arm", "ARM"], ["race_score", "RACE"], ["score", "SCORE"], ["lines", "LINES"],
  ["pieces", "PIECES"], ["avg_holes", "HOLES"], ["illegal", "ILLEGAL"],
  ["late", "LATE"], ["latency_ms", "MS/DEC"], ["tok_s", "TOK/S"], ["cost_usd", "COST $"],
];

async function loadBench() {
  const runs = await (await fetch("/api/benchmarks")).json();
  const body = $("bench-body");
  if (!runs.length) {
    body.textContent = "no benchmark runs yet — try: uv run tetris-bench --estimate";
    $("bench-stamp").textContent = "model × harness × effort";
    return;
  }
  const latest = runs[0];
  const raced = latest.race ? ` · race, ${latest.lanes ?? "?"} lanes (latency columns contended)` : "";
  $("bench-stamp").textContent = latest.recorded_at.slice(0, 19).replace("T", " ") + " UTC" + raced;
  const table = document.createElement("table");
  table.className = "bench-table";
  const head = table.insertRow();
  for (const [, label] of BENCH_COLS) {
    const th = document.createElement("th");
    th.textContent = label;
    head.appendChild(th);
  }
  latest.summary.forEach((row, i) => {
    const tr = table.insertRow();
    if (row.arm === "heuristic") tr.className = "control";
    else if (i === 0) tr.className = "winner";
    for (const [key] of BENCH_COLS) {
      const td = tr.insertCell();
      td.textContent = row[key] ?? ""; // older result files predate some columns
    }
  });
  body.replaceChildren(table);
  loadRollup();
}

/* ── BENCH: every recorded game of a day, rolled up by arm ── */
// A results file is one invocation. A campaign run an arm or a group at a
// time has several, and no table of its own — but every game is in runs/, so
// the server rebuilds one, with the speed columns the per-file summary lacks.
const ROLLUP_COLS = [
  ["arm", "ARM"], ["games", "GAMES"], ["race_score", "RACE"], ["score", "SCORE"], ["best_score", "BEST"],
  ["pieces", "PIECES"], ["topped_out", "TOPPED"], ["p50_s", "S/DEC"], ["p90_s", "P90"], ["max_s", "WORST"],
  ["late", "LATE"], ["api_errors", "API ERR"], ["tok_s", "TOK/S"], ["cost_usd", "COST $"],
];
const rollup = { day: null, seeds: "", match: "" };

async function loadRollup() {
  const query = new URLSearchParams();
  if (rollup.day) query.set("day", rollup.day);
  if (rollup.seeds) query.set("seeds", rollup.seeds);
  const board = await (await fetch(`/api/leaderboard?${query}`)).json();
  rollup.day = board.day;
  const days = $("rollup-day");
  days.replaceChildren(...board.days.map((d) => new Option(`${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}`, d)));
  days.value = board.day || "";
  const needle = rollup.match.trim().toLowerCase();
  const rows = board.rows.filter((r) => !needle || r.arm.toLowerCase().includes(needle));
  const table = document.createElement("table");
  table.className = "bench-table";
  const head = table.insertRow();
  for (const [, label] of ROLLUP_COLS) {
    const th = document.createElement("th");
    th.textContent = label;
    head.appendChild(th);
  }
  const best = rows.find((r) => r.decisions);   // the best arm that is a model, not a solver
  for (const row of rows) {
    const tr = table.insertRow();
    if (!row.decisions) tr.className = "control";
    else if (row === best) tr.className = "winner";
    tr.title = `seeds ${row.seeds.join(", ") || "?"} · ${row.decisions} timed decisions`;
    for (const [key] of ROLLUP_COLS) {
      const value = row[key];
      const td = tr.insertCell();
      td.textContent = value == null ? "—"
        : key === "cost_usd" ? (value ? value.toFixed(2) : "0")
        : ["p50_s", "p90_s", "max_s"].includes(key) ? value.toFixed(1)
        : value;
    }
  }
  $("rollup-body").replaceChildren(rows.length ? table : "no recorded runs match");
  $("rollup-stamp").textContent = `${rows.length} arms · ${rows.reduce((n, r) => n + r.games, 0)} games`;
}

/* ── LABEL mode ──
   One decision at a time, in the Typewriter's shape: pick a cartridge, step
   through its pieces, and for each one see the board it was taken on (on the
   LCD), the oracle's regret, Jev's typed judgments (re-asked on every step,
   abortable, last answers held while the next are on the wire), and the
   verdict the exemplar miner reads back. */

const ROWS = 18, COLS = 10, CELL = 8;   // the 10×18 well drawn 8px a cell, centred on the 160×144 LCD
const BOARD_X = (160 - COLS * CELL) / 2;
const JEV_DEBOUNCE_MS = 120;

function drawBoard(d) {
  // Game Boy greens: the well is the light shade, settled cells the darkest,
  // the placed piece one step lighter so it reads as "just landed", and the
  // oracle's pick (when it differs) an outline the eye can compare against.
  ctx.fillStyle = "#0f380f";
  ctx.fillRect(0, 0, 160, 144);
  ctx.fillStyle = "#9bbc0f";
  ctx.fillRect(BOARD_X, 0, COLS * CELL, ROWS * CELL);
  d.board.forEach((row, r) => {
    for (let c = 0; c < COLS; c++) {
      if (row[c] !== "#") continue;
      ctx.fillStyle = "#0f380f";
      ctx.fillRect(BOARD_X + c * CELL, r * CELL, CELL, CELL);
      ctx.fillStyle = "#306230";
      ctx.fillRect(BOARD_X + c * CELL + 1, r * CELL + 1, CELL - 2, CELL - 2);
    }
  });
  for (const [r, c] of d.placed_cells || []) {
    ctx.fillStyle = "#0f380f";
    ctx.fillRect(BOARD_X + c * CELL, r * CELL, CELL, CELL);
    ctx.fillStyle = "#8bac0f";
    ctx.fillRect(BOARD_X + c * CELL + 2, r * CELL + 2, CELL - 4, CELL - 4);
  }
  const placed = new Set((d.placed_cells || []).map(([r, c]) => `${r},${c}`));
  const bestDiffers = (d.best_cells || []).some(([r, c]) => !placed.has(`${r},${c}`));
  if (bestDiffers) {
    ctx.strokeStyle = "#0f380f";
    ctx.setLineDash([2, 2]);
    for (const [r, c] of d.best_cells) ctx.strokeRect(BOARD_X + c * CELL + 0.5, r * CELL + 0.5, CELL - 1, CELL - 1);
    ctx.setLineDash([]);
  }
  $("lcd-notice").classList.add("hidden");
}

function regretHeat(norm) {
  return norm >= 0.5 ? "hot" : norm >= 0.15 ? "warm" : "";
}

async function loadJevMeta() {
  if (state.deck.jev) return;
  try {
    state.deck.jev = await (await fetch("/api/jev/questions")).json();
  } catch {
    state.deck.jev = { questions: [], groups: [], setup: { configured: false } };
  }
}

async function loadDeck(runId) {
  document.querySelectorAll(".cart").forEach((c) => c.classList.toggle("inserted", c.dataset.runId === runId));
  await loadJevMeta();
  const deck = state.deck;
  deck.runId = runId;
  const body = await (await fetch(`/api/runs/${runId}/decisions`)).json();
  deck.decisions = body.decisions;
  deck.index = 0;
  deck.answers = deck.prevAnswers = null;
  // The replay verifies a prefix; a tuck or misread ends it. Say how much of
  // the run is on the deck so a 5-of-50 never reads as a 5-piece run.
  const verified = body.decisions.length === body.placed ? "" : ` · ${body.decisions.length} of ${body.placed} verified`;
  $("label-file").textContent = `runs/${runId}/labels.json${verified}`;
  $("label-empty").classList.toggle("hidden", true);
  $("label-deck").classList.remove("hidden");
  renderDeckList();
  showDecision(0);
}

function renderDeckList() {
  const list = $("deck-list");
  list.replaceChildren();
  state.deck.decisions.forEach((d, i) => {
    const li = document.createElement("li");
    li.dataset.index = i;
    const norm = d.grade?.regret_norm ?? 0;
    const verdict = d.label?.verdict || "";
    li.innerHTML =
      `<span class="t">t${d.turn}</span><span class="p">${d.piece}</span>` +
      `<span class="bar"><i class="${regretHeat(norm)}" style="width:${Math.round(norm * 100)}%"></i></span>` +
      `<span class="r">${d.grade ? d.grade.regret.toFixed(1) : "—"}</span>` +
      `<span class="v ${verdict}">${verdict === "promote" ? "★" : verdict === "exclude" ? "✕" : ""}</span>`;
    li.onclick = () => showDecision(i);
    list.appendChild(li);
  });
  renderDeckCounts();
}

function renderDeckCounts() {
  const ds = state.deck.decisions;
  const promoted = ds.filter((d) => d.label?.verdict === "promote").length;
  const excluded = ds.filter((d) => d.label?.verdict === "exclude").length;
  $("d-counts").textContent = `${promoted} promoted · ${excluded} excluded`;
}

function currentDecision() {
  return state.deck.decisions[state.deck.index] || null;
}

function showDecision(i) {
  const deck = state.deck;
  if (!deck.decisions.length) return;
  deck.index = Math.max(0, Math.min(i, deck.decisions.length - 1));
  const d = currentDecision();
  drawBoard(d);
  $("d-pos").textContent = `${deck.index + 1}/${deck.decisions.length}`;
  $("d-piece").textContent = `${d.piece} → ${d.next_piece}`;
  const g = d.grade;
  const regretOut = $("d-regret");
  regretOut.textContent = g ? g.regret.toFixed(1) : "—";
  regretOut.className = g ? regretHeat(g.regret_norm).replace(/^(.)/, "regret-$1") : "";
  $("d-rank").textContent = g ? `${g.rank}/${g.legal_count}` : "—";
  $("d-chosen").textContent = `r${d.rotation} c${d.col}`;
  $("d-best").textContent = g ? `r${g.best[0]} c${g.best[1]}` : "—";
  $("d-result").textContent = d.lines_delta ? `${d.lines_delta} LINE${d.lines_delta > 1 ? "S" : ""}` : `${d.holes} HOLES`;
  const bar = $("d-regret-bar");
  bar.style.width = `${Math.round((g?.regret_norm ?? 0) * 100)}%`;
  bar.className = `regret-fill ${g ? regretHeat(g.regret_norm) : ""}`;
  renderVerdict();
  document.querySelectorAll("#deck-list li").forEach((li) => li.classList.toggle("current", Number(li.dataset.index) === deck.index));
  document.querySelector("#deck-list li.current")?.scrollIntoView({ block: "nearest" });
  askJev();
}

function renderVerdict() {
  const d = currentDecision();
  const verdict = d?.label?.verdict || "";
  const chip = $("d-verdict");
  chip.textContent = verdict ? `${verdict.toUpperCase()}${d.label.source === "jev" ? " · via jev" : ""}` : "";
  chip.className = `verdict-chip ${verdict}`;
  $("v-promote").classList.toggle("on", verdict === "promote");
  $("v-exclude").classList.toggle("on", verdict === "exclude");
  const proposal = state.deck.answers?.verdict?.choice;
  $("v-accept").classList.toggle("hidden", !(proposal === "promote" || proposal === "exclude") || proposal === verdict);
}

/* Jev: one call per decision, every question at once. A step cancels the
   pending debounce and aborts the request in flight, so paging quickly never
   queues stale work, and the meters keep the last answers until new ones land. */
function setJevStatus(text, cls) {
  const el = $("jev-status");
  el.textContent = text;
  el.className = `jev-status${cls ? ` ${cls}` : ""}`;
}

function askJev() {
  const deck = state.deck;
  clearTimeout(deck.timer);
  deck.asking?.abort();
  const setup = deck.jev?.setup;
  if (setup && !setup.configured) {
    setJevStatus(`needs ${setup.keyVar}`, "needs-setup");
    const notice = $("jev-notice");
    notice.innerHTML = `No TypeSafe key: set <code>${setup.keyVar}</code> in the viewer's environment ` +
      `(<a href="${setup.consoleUrl}" target="_blank" rel="noreferrer">get one</a>) and restart it. ` +
      `Labels still work without Jev.`;
    notice.classList.remove("hidden");
    renderMeters();
    return;
  }
  $("jev-notice").classList.add("hidden");
  const d = currentDecision();
  if (!d) return;
  const ctrl = new AbortController();
  deck.asking = ctrl;
  deck.timer = setTimeout(async () => {
    setJevStatus("asking…", "asking");
    const started = performance.now();
    try {
      const res = await fetch(`/api/runs/${deck.runId}/decisions/${d.turn}/judge`, { method: "POST", signal: ctrl.signal });
      const body = await res.text();
      let data = null;
      try { data = JSON.parse(body); } catch { /* an HTML error page; fall through to HTTP status */ }
      if (ctrl.signal.aborted) return;
      if (!res.ok || !data) {
        setJevStatus(data?.detail?.error || data?.detail?.reason || `HTTP ${res.status}`, "error");
        return;
      }
      deck.prevAnswers = deck.answers;
      deck.answers = data.answers;
      setJevStatus(`${Object.keys(data.answers).length} questions · ${Math.round(performance.now() - started)} ms`, "ok");
      renderMeters();
      renderVerdict();
    } catch (err) {
      if (err?.name === "AbortError") return;
      setJevStatus(String(err), "error");
    }
  }, JEV_DEBOUNCE_MS);
}

/* Answer → one 0–1 number for the bar: P(yes) for noul, position on the
   scale for score, the winner's probability for choice. */
function fillOf(meta, a) {
  if (!a) return 0;
  if (a.type === "noul") return a.noul;
  if (a.type === "score") return (meta.criteria?.length > 1) ? a.score / (meta.criteria.length - 1) : 0;
  if (a.type === "choice") return a.probabilities?.[a.choice] ?? a.confidence ?? 0;
  return 0;
}

function headlineOf(meta, a) {
  if (!a) return { text: "—", detail: "" };
  const pct = (p) => `${Math.round(p * 100)}%`;
  if (a.type === "noul") return { text: a.noul >= 0.5 ? "Yes" : "No", detail: pct(a.noul) };
  if (a.type === "score") {
    const levels = meta.criteria || [];
    const i = Math.max(0, Math.min(levels.length - 1, Math.round(a.score)));
    return { text: levels[i] ?? a.score.toFixed(2), detail: a.score.toFixed(2) };
  }
  if (a.type === "choice") return { text: a.choice, detail: pct(a.probabilities?.[a.choice] ?? a.confidence ?? 0) };
  return { text: "—", detail: "" };
}

function moved(prev, next) {
  if (!prev || !next || prev.type !== next.type) return false;
  if (next.type === "noul") return (prev.noul >= 0.5) !== (next.noul >= 0.5) || Math.abs(prev.noul - next.noul) >= 0.15;
  if (next.type === "score") return Math.abs(prev.score - next.score) >= 0.75;
  if (next.type === "choice") return prev.choice !== next.choice;
  return false;
}

function renderMeters() {
  const deck = state.deck;
  const root = $("jev-meters");
  root.replaceChildren();
  if (!deck.jev) return;
  for (const group of deck.jev.groups) {
    const box = document.createElement("div");
    box.className = "jev-group";
    box.innerHTML = `<div class="jev-group-head"><b>${group.title.toUpperCase()}</b><span>${group.blurb}</span></div>`;
    for (const meta of deck.jev.questions.filter((q) => q.group === group.id)) {
      const a = deck.answers?.[meta.id];
      const { text, detail } = headlineOf(meta, a);
      const row = document.createElement("div");
      row.className = "jev-row";
      row.dataset.q = meta.id;
      if (a?.type === "noul" && a.noul < 0.5) row.classList.add("no");
      if (moved(deck.prevAnswers?.[meta.id], a)) row.classList.add("flash");
      row.innerHTML =
        `<span class="jev-label">${meta.label}</span>` +
        `<span class="jev-bar"><i class="jev-fill" style="width:${Math.round(fillOf(meta, a) * 100)}%"></i></span>` +
        `<span class="jev-answer" data-value="${text}">${text}${detail ? `<small>${detail}</small>` : ""}</span>`;
      box.appendChild(row);
    }
    root.appendChild(box);
  }
}

/* Verdicts: written to runs/<id>/labels.json, which the exemplar miner reads. */
async function setVerdict(verdict, source = "human") {
  const deck = state.deck;
  const d = currentDecision();
  if (!d) return;
  const url = `/api/runs/${deck.runId}/labels/${d.turn}`;
  let res;
  if (verdict) {
    res = await fetch(url, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ verdict, source, jev: deck.answers }),
    });
    if (res.ok) d.label = await res.json();
  } else {
    res = await fetch(url, { method: "DELETE" });
    if (res.ok || res.status === 404) d.label = null;
  }
  if (!res.ok && res.status !== 404) { setJevStatus(`label HTTP ${res.status}`, "error"); return; }
  renderVerdict();
  const li = document.querySelector(`#deck-list li[data-index="${deck.index}"] .v`);
  if (li) {
    const v = d.label?.verdict || "";
    li.className = `v ${v}`;
    li.textContent = v === "promote" ? "★" : v === "exclude" ? "✕" : "";
  }
  renderDeckCounts();
}

$("d-prev").onclick = () => showDecision(state.deck.index - 1);
$("d-next").onclick = () => showDecision(state.deck.index + 1);
$("v-promote").onclick = () => setVerdict("promote");
$("v-exclude").onclick = () => setVerdict("exclude");
$("v-clear").onclick = () => setVerdict(null);
$("v-accept").onclick = () => {
  const proposal = state.deck.answers?.verdict?.choice;
  if (proposal === "promote" || proposal === "exclude") setVerdict(proposal, "jev");
};

window.addEventListener("keydown", (e) => {
  if (state.mode !== "label" || !state.deck.decisions.length) return;
  if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA") return;
  const actions = {
    ArrowLeft: () => showDecision(state.deck.index - 1),
    ArrowRight: () => showDecision(state.deck.index + 1),
    p: () => setVerdict("promote"),
    x: () => setVerdict("exclude"),
    c: () => setVerdict(null),
    j: () => $("v-accept").click(),
  };
  const action = actions[e.key];
  if (!action) return;
  e.preventDefault();
  action();
});

/* ── mode switching ── */
function setMode(mode) {
  state.mode = mode;
  for (const m of MODES) $(`btn-${m}`).classList.toggle("active", mode === m);
  $("shelf").classList.toggle("hidden", mode !== "replay" && mode !== "label");
  $("replay-deck").classList.toggle("hidden", mode !== "replay");
  $("bench-panel").classList.toggle("hidden", mode !== "bench");
  $("race-panel").classList.toggle("hidden", mode !== "race");
  // The single hero device and its telemetry make no sense beside the grid.
  $("gameboy").classList.toggle("hidden", mode === "race");
  $("telemetry").classList.toggle("hidden", mode === "race" || mode === "label");
  $("label-panel").classList.toggle("hidden", mode !== "label");
  $("lcd-notice").classList.remove("hidden");
  // resetHud clears slot 0, which in RACE is lane 1's tile — switching tabs
  // must not wipe a lane that is still playing.
  if (mode !== "race") resetHud();
  if (mode !== "label") { clearTimeout(state.deck.timer); state.deck.asking?.abort(); }
  if (mode === "replay") { setPlaying(false); loadShelf(); setPlayMode(false); }
  else if (mode === "bench") { setPlaying(false); loadBench(); setPlayMode(false); }
  else if (mode === "race") { setPlaying(false); setPlayMode(false); buildRaceGrid(); connectLive(); }
  else if (mode === "label") {
    setPlaying(false); setPlayMode(false);
    loadShelf().then(() => { if (state.deck.runId) loadDeck(state.deck.runId); });
  }
  else { connectLive(); connectInput(); }
}

const MODES = ["live", "race", "replay", "bench", "label"];
$("btn-live").onclick = () => setMode("live");
$("btn-race").onclick = () => setMode("race");
$("btn-replay").onclick = () => setMode("replay");
$("btn-bench").onclick = () => setMode("bench");
$("btn-label").onclick = () => setMode("label");
$("pad-select").onclick = () => setMode(MODES[(MODES.indexOf(state.mode) + 1) % MODES.length]);
$("pad-start").onclick = () => state.run && setPlaying(!state.playing);
$("t-play").onclick = () => state.run && setPlaying(!state.playing);
$("t-speed").onclick = cycleSpeed;
$("pad-a").onclick = cycleSpeed;
$("pad-b").onclick = () => { state.speed = 1; $("t-speed").textContent = "1×"; if (state.playing) setPlaying(true); };
$("t-scrub").oninput = (e) => { setPlaying(false); showFrame(parseInt(e.target.value, 10)); };

$("race-replay").onclick = loadRaceReplay;
$("race-play").onclick = () => replay.max && setRacePlaying(!replay.playing);
$("race-speed").onclick = cycleRaceSpeed;
$("race-sync").onclick = () => {
  if (!replay.frames.size) return;
  const wasPlaying = replay.playing;
  replay.index = 0;
  setRaceSync(SYNCS[(SYNCS.indexOf(replay.sync) + 1) % SYNCS.length]);
  setRacePlaying(wasPlaying);
};
$("rollup-day").onchange = (e) => { rollup.day = e.target.value; loadRollup(); };
$("rollup-seeds").onchange = (e) => { rollup.seeds = e.target.value; loadRollup(); };
$("rollup-match").oninput = (e) => { rollup.match = e.target.value; loadRollup(); };
$("compare-go").onclick = startCompare;
$("race-pick").onchange = (e) => pickRace(e.target.value);
$("compare-clear").onclick = clearCompare;
$("compare-filter").oninput = (e) => { compare.filter = e.target.value; renderCompare(); };
$("race-scrub").oninput = (e) => { setRacePlaying(false); showRaceFrame(parseInt(e.target.value, 10)); };

renderHud();
setMode("live");
