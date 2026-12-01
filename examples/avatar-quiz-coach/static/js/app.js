// @ts-check
/**
 * Viva app controller: lobby → research → quiz → results.
 *
 * The speech backend's LLM is the coach in a live conversation (see
 * realtime.js): it talks, can be interrupted, and calls grader tools that the
 * browser runs against the Python server, which researches topics, grades
 * every answer and keeps score. The browser also drives the avatar.
 */

import { COACHES } from "./coaches.js";
import { RealtimeVoice } from "./realtime.js";
import { confetti } from "./confetti.js";
import { Quacker, quackify } from "./quack.js";

/** @typedef {import("./avatar.js").Avatar | import("./splat-avatar.js").SplatAvatar | import("./robot-avatar.js").RobotAvatar} Avatar */

const $ = (/** @type {string} */ sel) => /** @type {HTMLElement} */ (document.querySelector(sel));
const LEVELS = { 1: ["Easy", "easy"], 2: ["Medium", ""], 3: ["Hard", "hard"] };

const store = {
  get(/** @type {string} */ k, d = "") {
    try {
      return localStorage.getItem(`viva.${k}`) ?? d;
    } catch {
      return d;
    }
  },
  set(/** @type {string} */ k, /** @type {string} */ v) {
    try {
      localStorage.setItem(`viva.${k}`, v);
    } catch {}
  },
};

const S = {
  /** @type {any} */ cfg: { mode: "manual" },
  /** Latest speculative transcript, the one already prefetched, and when the mic was last loud. */
  snap: { text: "", sent: "", lastLoud: 0 },
  /** Spoken text by response id (it streams in ahead of the audio). */
  lineText: new Map(),
  /** What the student said since the coach last spoke, graded when the coach calls check_answer. */
  heard: /** @type {string[]} */ ([]),
  lastFinalAt: 0,
  /**
   * The last grade that gave a clue, until the student has heard it: if they
   * go on talking first, it is taken back (see retractCheck).
   * @type {{ callId: string, itemId: string, graded: string[], sentAt: number, replyId: string } | null}
   */
  lastCheck: null,
  /** Responses that called a tool, and ones that wrote a tool call as text instead. */
  toolResponses: new Set(),
  badResponses: new Set(),
  retriedCall: false,
  /** What the coach said lately (to spot its own voice coming back through the mic). @type {{ t: number, text: string }[]} */
  coachSaid: [],
  /** Responses to drop: the backend answering the coach's own echo. */
  dropped: new Set(),
  echoAt: 0,
  overCoach: false,
  /** Short fillers in the coach's voice, played while the grader works; kept across calls. @type {{ pcm: Int16Array, plays: number, line: string, quacks?: Int16Array }[]} */
  fillers: [],
  /** @type {{ pcm: Int16Array, plays: number, line: string, quacks?: Int16Array } | null} */ lastFiller: null,
  /** @type {RealtimeVoice | null} */ fillersFor: null,
  /** Grader tool calls not yet answered. */
  toolsPending: 0,
  /** Replies to redo once they end, because the speech server refused their voice. @type {Set<string>} */
  redoReplies: new Set(),
  /** The next question's own turn, asked once the verdict reply is written. @type {{ text: string, question: string, run: number, replyId: string } | null} */
  pendingAsk: null,
  /** The server lost the quiz (it restarted): going back to the lobby. */
  expiring: false,
  /** Seconds of audio received per response id, and ids whose audio is complete. */
  lineAudio: new Map(),
  lineDone: new Set(),
  coachKey: "reachy",
  /** @type {any} */ coach: null,
  phase: "lobby",
  difficulty: "pro",
  /** @type {any} */ pack: null,
  /** @type {any} */ game: null,
  /** @type {any} */ question: null,
  /** @type {any} */ lastState: null,
  /** @type {Avatar | null} */ avatar: null,
  avatarReady: /** @type {Promise<void> | null} */ (null),
  /** @type {RealtimeVoice | null} */ voice: null,
  voiceOk: false,
  bargeIn: store.get("bargein", "1") === "1",
  /** Barge-in once the echo check says the mic doesn't hear the coach. @type {"probe" | "full" | "half"} */
  duplex: "probe",
  coachTalking: false,
  responseActive: false,
  responseHadAudio: false,
  unmuteTimer: 0,
  turnChain: Promise.resolve(),
  researchAbort: /** @type {AbortController | null} */ (null),
  partial: "",
  runId: 0,
  /** @type {any} */ lastPlacement: null,
};

// ── Boot ─────────────────────────────────────────────────────────────────

async function boot() {
  S.cfg = await fetch("api/config").then((r) => r.json()).catch(() => ({ mode: "manual" }));
  const wanted = new URLSearchParams(location.search).get("coach") || store.get("coach", "reachy");
  S.coachKey = wanted in COACHES ? wanted : "reachy";
  S.coach = COACHES[/** @type {keyof typeof COACHES} */ (S.coachKey)];
  document.querySelectorAll(".coach-name").forEach((el) => (el.textContent = S.coach.name));
  if (/** @type {any} */ (S.coach).quack) {
    // It speaks duck: say so where the lobby says what the coach does.
    const lead = document.querySelector("#view-lobby .lead");
    if (lead) lead.insertAdjacentHTML("beforeend", ` <b>${escapeHtml(S.coach.name)} only speaks duck: read along in the subtitles.</b>`);
  }
  setupUi();
  loadTopics();
  renderLobbyBoard();

  // Each coach has its own renderer; load only the one on screen.
  S.avatarReady = (S.coach.renderer === "splat"
    ? import("./splat-avatar.js").then((m) => new m.SplatAvatar($("#avatar"), /** @type {any} */ (S.coach)))
    : S.coach.renderer === "robot"
      ? import("./robot-avatar.js").then((m) => new m.RobotAvatar($("#avatar"), /** @type {any} */ (S.coach)))
      : import("./avatar.js").then((m) => new m.Avatar($("#avatar"), /** @type {any} */ (S.coach)))
  )
    .then((avatar) => {
      S.avatar = avatar;
      return avatar.init((ev) => {
        if (ev.lengthComputable) $("#avatar-pct").textContent = `${Math.round((ev.loaded / ev.total) * 100)}%`;
      });
    })
    .then(() => {
      $("#avatar-loading").classList.add("done");
      updateLipsyncInfo();
    })
    .catch((err) => {
      console.error(err);
      $("#avatar-loading").innerHTML = "<span>Couldn't load the 3D avatar (WebGL needed). The quiz still works.</span>";
    });
}

function setupUi() {
  $("#coach-pick").querySelectorAll("button").forEach((b) => {
    const key = /** @type {HTMLElement} */ (b).dataset.coach || "reachy";
    const active = key === S.coachKey;
    b.classList.toggle("on", active);
    b.setAttribute("aria-selected", String(active));
    b.addEventListener("click", () => {
      if (key === S.coachKey) return;
      store.set("coach", key);
      const url = new URL(location.href);
      url.searchParams.delete("coach");
      location.href = url.toString();
    });
  });
  const onScroll = () => document.body.classList.toggle("scrolled", window.scrollY > 12);
  window.addEventListener("scroll", onScroll, { passive: true });
  onScroll();
  $("#btn-signin").hidden = !S.cfg.oauth || !!S.cfg.user;
  if (S.cfg.loginUrl) /** @type {HTMLAnchorElement} */ ($("#btn-signin")).href = S.cfg.loginUrl;
  const nameInput = /** @type {HTMLInputElement} */ ($("#player-name"));
  if (S.cfg.user) {
    $("#name-field").innerHTML = `<span>Playing as</span><span class="verified">@${escapeHtml(S.cfg.user)} ✓</span>`;
    const account = $("#account");
    const pic = S.cfg.avatar
      ? `<img class="account-avatar" src="${escapeHtml(S.cfg.avatar)}" alt="">`
      : `<span class="account-avatar">${escapeHtml(S.cfg.user[0].toUpperCase())}</span>`;
    account.innerHTML = `${pic}<span class="account-name">${escapeHtml(S.cfg.user)}</span>${
      S.cfg.logoutUrl ? `<a class="account-out" href="${escapeHtml(S.cfg.logoutUrl)}">Sign out</a>` : ""
    }`;
    account.hidden = false;
  } else if (S.cfg.loginRequired) {
    $("#name-field").innerHTML = `<a class="signin-cta" href="${escapeHtml(S.cfg.loginUrl || "oauth/huggingface/login")}">Sign in with Hugging Face</a>`;
  } else {
    nameInput.value = store.get("name");
    nameInput.addEventListener("change", () => store.set("name", nameInput.value.trim()));
  }

  $("#difficulty").addEventListener("click", (e) => {
    const b = /** @type {HTMLElement} */ (e.target).closest("button");
    if (!b) return;
    S.difficulty = b.dataset.v || "pro";
    $("#difficulty").querySelectorAll("button").forEach((x) => {
      x.classList.toggle("on", x === b);
      x.setAttribute("aria-checked", String(x === b));
    });
  });

  $("#topic-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const topic = /** @type {HTMLInputElement} */ ($("#topic-input")).value.trim();
    if (topic.length < 2) return $("#topic-input").focus();
    startRun({ topic, difficulty: S.difficulty });
  });

  $("#type-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = /** @type {HTMLInputElement} */ ($("#type-input"));
    const text = input.value.trim();
    if (!text) return;
    input.value = "";
    submitTurn(text);
  });

  $("#view-quiz").querySelectorAll("[data-intent]").forEach((b) =>
    b.addEventListener("click", () => {
      const intent = /** @type {HTMLElement} */ (b).dataset.intent || "";
      submitTurn("", intent);
    }),
  );

  $("#research-cancel").addEventListener("click", () => backToLobby());
  $("#btn-new").addEventListener("click", () => backToLobby());
  $("#btn-again").addEventListener("click", () => S.pack && startRun({ packId: S.pack.id, title: S.pack.title, emoji: S.pack.emoji }));
  $("#btn-drill").addEventListener("click", () => {
    const missed = S.game?.summary?.missed || [];
    if (S.pack && missed.length) startRun({ packId: S.pack.id, title: S.pack.title, emoji: S.pack.emoji, questionIds: missed });
  });

  // Dialogs
  document.querySelectorAll("dialog [data-close]").forEach((b) =>
    b.addEventListener("click", () => /** @type {HTMLDialogElement} */ (b.closest("dialog")).close()),
  );
  document.querySelectorAll("dialog").forEach((d) =>
    d.addEventListener("click", (e) => {
      if (e.target === d) d.close();
    }),
  );
  $("#btn-board").addEventListener("click", openBoard);
  $("#lobby-board-more").addEventListener("click", openBoard);
  $("#board-period").addEventListener("click", (e) => {
    const b = /** @type {HTMLElement} */ (e.target).closest("button");
    if (!b) return;
    $("#board-period").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    refreshBoardDialog();
  });
  $("#board-topic").addEventListener("change", refreshBoardDialog);

  const barge = /** @type {HTMLInputElement} */ ($("#opt-bargein"));
  barge.checked = S.bargeIn;
  barge.addEventListener("change", () => {
    S.bargeIn = barge.checked;
    store.set("bargein", S.bargeIn ? "1" : "0");
    applyMicGate();
  });
  if (S.cfg.mode === "manual") {
    $("#server-field").hidden = false;
    const server = /** @type {HTMLInputElement} */ ($("#opt-server"));
    server.value = store.get("server", "ws://localhost:8765/v1/realtime");
    server.addEventListener("change", () => store.set("server", server.value.trim()));
  }
  $("#btn-settings").addEventListener("click", () => {
    updateLipsyncInfo();
    /** @type {HTMLDialogElement} */ ($("#settings-dialog")).showModal();
  });
}

function updateLipsyncInfo() {
  const src = S.avatar?.lipsyncSource === "server" ? "server visemes (phoneme-based)" : "in-browser HeadAudio (audio-based)";
  $("#lipsync-info").textContent = `Lip-sync: ${src}.`;
}

// ── Lobby ────────────────────────────────────────────────────────────────

async function loadTopics() {
  const data = await fetch("api/topics").then((r) => r.json()).catch(() => ({ featured: [], popular: [] }));
  const plays = Object.fromEntries((data.popular || []).map((/** @type {any} */ p) => [p.slug, p.plays]));
  const grid = $("#featured");
  grid.innerHTML = "";
  for (const p of data.featured) {
    const b = document.createElement("button");
    b.className = "card";
    b.innerHTML = `<span class="emoji">${escapeHtml(p.emoji)}</span><b>${escapeHtml(p.title)}</b><span>${escapeHtml(p.tagline || "")}</span>${
      plays[p.slug] ? `<span class="plays">${plays[p.slug]} plays</span>` : ""
    }`;
    b.addEventListener("click", () => startRun({ packId: p.id, title: p.title, emoji: p.emoji }));
    grid.append(b);
  }
  const select = /** @type {HTMLSelectElement} */ ($("#board-topic"));
  const seen = new Set();
  for (const p of [...data.featured, ...(data.popular || [])]) {
    if (seen.has(p.slug)) continue;
    seen.add(p.slug);
    select.append(new Option(`${p.emoji || "🎓"} ${p.title}`, p.slug));
  }
}

async function fetchBoard(/** @type {string} */ slug, /** @type {string} */ period, limit = 10) {
  const q = new URLSearchParams({ period, limit: String(limit) });
  if (slug) q.set("slug", slug);
  const data = await fetch(`api/leaderboard?${q}`).then((r) => r.json()).catch(() => ({ rows: [] }));
  return data.rows || [];
}

/** @param {HTMLElement} el @param {any[]} rows @param {{ me?: string, showTopic?: boolean }} [opt] */
function renderBoard(el, rows, opt = {}) {
  el.innerHTML = "";
  if (!rows.length) {
    el.innerHTML = `<li class="empty">No scores yet. Be the first!</li>`;
    return;
  }
  rows.forEach((r, i) => {
    const li = document.createElement("li");
    if (opt.me && r.player === opt.me) li.classList.add("me");
    const detail = opt.showTopic ? `${r.emoji || ""} ${r.title || ""}` : `${r.correct}/${r.total} correct · ${r.rank || ""}`;
    li.innerHTML = `<span class="pos">${i + 1}</span><span class="who"><b>${escapeHtml(r.player)}${
      r.verified ? '<span class="check">✓</span>' : ""
    }</b><span>${escapeHtml(detail)}</span></span><span class="pts">${r.score}</span>`;
    el.append(li);
  });
}

async function renderLobbyBoard() {
  let rows = await fetchBoard("", "week", 5);
  if (!rows.length) rows = await fetchBoard("", "all", 5);
  renderBoard($("#lobby-board"), rows, { showTopic: true, me: playerName() });
}

function openBoard() {
  /** @type {HTMLDialogElement} */ ($("#board-dialog")).showModal();
  refreshBoardDialog();
}

async function refreshBoardDialog() {
  const period = /** @type {HTMLElement} */ ($("#board-period").querySelector(".on"))?.dataset.v || "week";
  const slug = /** @type {HTMLSelectElement} */ ($("#board-topic")).value;
  const rows = await fetchBoard(slug, period, 25);
  renderBoard($("#board-list"), rows, { showTopic: !slug, me: playerName() });
}

function playerName() {
  return S.cfg.user || /** @type {HTMLInputElement | null} */ ($("#player-name"))?.value.trim() || store.get("name");
}

// ── Phases ───────────────────────────────────────────────────────────────

/** @param {string} phase */
function setPhase(phase) {
  S.phase = phase;
  document.body.dataset.phase = phase;
  for (const v of ["lobby", "research", "quiz", "results"]) $(`#view-${v}`).hidden = v !== phase;
  $("#hud").hidden = phase !== "quiz" && phase !== "results";
  $("#panel").scrollTop = 0;
}

const ASK_STOPWORDS = new Set("a an the of to in on and or is are was were what why how when where which who does do did it its for with that this as be by from".split(" "));

/**
 * Whether a coach line already asks this question: most of its content words are in it.
 * @param {string} spoken @param {string} question
 */
function asksQuestion(spoken, question) {
  const said = new Set(wordsOf(spoken));
  const words = wordsOf(question).filter((w) => !ASK_STOPWORDS.has(w));
  return words.length > 0 && words.filter((w) => said.has(w)).length / words.length >= 0.6;
}

/** One Quacker per reply, for a coach that speaks duck. @type {Map<string, Quacker>} */
const quackers = new Map();

/** The voice's audio as quacks, same length, so subtitles and timing hold. @param {string} id @param {Int16Array} pcm */
function inDuck(id, pcm) {
  let q = quackers.get(id);
  if (!q) {
    if (quackers.size > 8) quackers.clear();
    quackers.set(id, (q = new Quacker()));
  }
  return q.process(pcm);
}

/** End the voice call: close the connection and the microphone. The next quiz dials again. */
function hangUp() {
  S.pendingAsk = null;
  if (!S.voice) return;
  S.voice.close();
  S.voice = null;
  S.voiceOk = false;
  S.coachTalking = false;
  setVoiceLine("Call ended", "");
}

/**
 * After the results: once the coach has said goodbye and nobody has spoken
 * for a moment, end the call, so the microphone isn't left open.
 * @param {number} run
 */
async function endCallWhenDone(run) {
  const started = performance.now();
  let quietSince = 0;
  while (performance.now() - started < 60000) {
    await sleep(300);
    if (S.runId !== run || S.phase !== "results" || !S.voice) return;
    const busy = S.coachTalking || S.voice.replying || S.voice.speaking || S.avatar?.playing || S.toolsPending;
    if (busy) quietSince = 0;
    else if (!quietSince) quietSince = performance.now();
    else if (performance.now() - quietSince > 2500) break;
  }
  if (S.runId !== run || S.phase !== "results") return;
  hangUp();
  $("#r-call").hidden = false;
}

const RESET_LINE = "Sorry, I lost our place because the app just restarted. Pick the topic again and we'll start fresh.";

/**
 * The server no longer knows this quiz: it restarted (an update, a crash) and
 * quizzes live in its memory. Let the coach finish saying so, then go back to
 * the lobby with a note, instead of failing on every answer.
 */
async function quizExpired() {
  if (S.expiring || !S.game) return;
  S.expiring = true;
  const run = S.runId;
  try {
    const started = performance.now();
    await sleep(1200);
    while (performance.now() - started < 12000 && (S.coachTalking || S.voice?.replying || S.avatar?.playing)) await sleep(200);
    if (S.runId !== run) return;
    backToLobby();
    toast("The app restarted, so your quiz was reset. Pick a topic to start again.", "info");
  } finally {
    S.expiring = false;
  }
}

/** @param {unknown} err */
const isExpired = (err) => /** @type {any} */ (err)?.status === 404;

function backToLobby() {
  S.runId++;
  S.researchAbort?.abort();
  hangUp();
  S.game = null;
  S.avatar?.interrupt();
  hideCaption();
  setPhase("lobby");
  renderLobbyBoard();
  loadTopics();
}

/**
 * Start a quiz: research (or load) the pack while the voice connects.
 * @param {{ topic?: string, difficulty?: string, packId?: string, title?: string, emoji?: string, questionIds?: number[] }} opts
 */
async function startRun(opts) {
  S.pendingAsk = null;
  if (S.cfg.loginRequired && !S.cfg.user) {
    toast(`Sign in with Hugging Face (top right) to play with ${S.coach.name}.`, "info");
    $("#btn-signin").classList.add("pulse");
    return;
  }
  const run = ++S.runId;
  S.avatar?.resume(); // inside the click: unlocks audio on iOS/Safari
  S.game = null;
  S.question = null;
  setPhase("research");
  $("#research-title").textContent = opts.title || opts.topic || "";
  $("#research-emoji").textContent = opts.emoji || "📚";
  $("#research-sources").innerHTML = "";
  $("#research-steps").querySelectorAll("li").forEach((li) => li.classList.remove("active", "done"));
  setResearchStage(opts.packId ? "write" : "plan");
  $("#research-steps").hidden = !!opts.packId;

  const voiceP = ensureVoice();
  let greeted = false;
  voiceP.then((ok) => {
    if (ok && run === S.runId && S.phase === "research" && !opts.packId) {
      greeted = true;
      const topic = opts.topic || "";
      const what = topic.length <= 60 && !/https?:/.test(topic) ? `"${topic}"` : "the topic the student picked";
      S.voice?.respond(
        `In one short, upbeat sentence, react to ${what} as a quiz topic and say you need a few seconds to read up on it.`,
      );
    }
  });

  let pack = null;
  try {
    pack = opts.packId ? { id: opts.packId } : await research(opts.topic || "", opts.difficulty || "pro");
  } catch (err) {
    if (run !== S.runId) return;
    toast(/** @type {Error} */ (err).message || "Research failed.");
    backToLobby();
    return;
  }
  if (run !== S.runId) return;

  let game;
  try {
    game = await postJson("api/game", {
      pack_id: pack.id,
      player: playerName(),
      coach: S.coach.name,
      question_ids: opts.questionIds || null,
    });
  } catch (err) {
    toast(/** @type {Error} */ (err).message);
    backToLobby();
    return;
  }
  if (run !== S.runId) return;
  await Promise.race([voiceP, sleep(opts.packId ? 6000 : 1500)]);
  if (run !== S.runId) return;

  S.pack = game.pack;
  S.game = game;
  S.question = game.question;
  S.lastState = game.state;
  $("#hud-topic").textContent = `${game.pack.emoji} ${game.pack.title}`;
  updateHud(game.state, true);
  renderQuestion(game.question);
  resetAnswer();
  setPhase("quiz");
  if (!S.voiceOk) {
    toast(`Voice isn't available, so ${S.coach.name}'s lines appear as captions and you can type your answers.`, "info");
  }
  S.avatar?.setMood("happy");
  S.heard = [];
  if (S.voice && S.voiceOk) {
    // From here the backend's LLM runs the quiz, with the grader as its tools.
    S.voice.configure({ instructions: game.voice.instructions, tools: game.voice.tools });
    S.voice.respond(greeted ? game.voice.opening_greeted : game.voice.opening);
  } else {
    showCaption(game.say);
  }
}

/** @param {string} stage */
function setResearchStage(stage) {
  const order = ["plan", "search", "read", "write"];
  const idx = order.indexOf(stage);
  $("#research-steps").querySelectorAll("li").forEach((li) => {
    const i = order.indexOf(/** @type {HTMLElement} */ (li).dataset.stage || "");
    li.classList.toggle("done", i < idx);
    li.classList.toggle("active", i === idx);
  });
}

/**
 * Stream /api/research (SSE over POST) and resolve with the pack.
 * @param {string} topic @param {string} difficulty
 */
async function research(topic, difficulty) {
  S.researchAbort = new AbortController();
  const resp = await fetch("api/research", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ topic, difficulty, count: 8 }),
    signal: S.researchAbort.signal,
  });
  if (!resp.ok || !resp.body) throw new Error(`Research failed (${resp.status})`);
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf("\n\n")) !== -1) {
      const line = buf.slice(0, cut).replace(/^data: /, "");
      buf = buf.slice(cut + 2);
      let ev;
      try {
        ev = JSON.parse(line);
      } catch {
        continue;
      }
      if (ev.type === "status") setResearchStage(ev.stage);
      else if (ev.type === "source") addSource(ev);
      else if (ev.type === "error") throw new Error(ev.message);
      else if (ev.type === "pack") {
        setResearchStage("done");
        $("#research-title").textContent = ev.pack.title;
        $("#research-emoji").textContent = ev.pack.emoji;
        return ev.pack;
      }
    }
  }
  throw new Error("Research ended without a quiz.");
}

/** @param {{ title: string, url: string, site: string }} src */
function addSource(src) {
  const a = document.createElement("a");
  a.className = "source";
  a.href = src.url;
  a.target = "_blank";
  a.rel = "noopener";
  a.innerHTML = `<b>${escapeHtml(src.title)}</b><span>${escapeHtml(src.site)}</span>`;
  $("#research-sources").append(a);
}

// ── Voice ────────────────────────────────────────────────────────────────

/** Connect mic + speech backend once; resolves true when ready. */
async function ensureVoice() {
  if (S.voice && S.voiceOk) return true;
  setVoiceLine("Connecting voice…", "");
  try {
    await S.avatarReady;
    const avatar = /** @type {Avatar} */ (S.avatar);
    const ctx = avatar.audioCtx;
    if (!ctx) throw new Error("Audio unavailable");
    const mic = new URLSearchParams(location.search).has("fakemic")
      ? fakeMic(ctx)
      : await navigator.mediaDevices.getUserMedia({
          audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
        });
    const voice = new RealtimeVoice({ audioCtx: ctx, voice: S.cfg.voice || S.coach.voice });
    wireVoice(voice);
    S.voice = voice;
    const wsUrl = S.cfg.mode === "manual" ? store.get("server", "ws://localhost:8765/v1/realtime") : S.cfg.wsUrl;
    await voice.connect({ mode: S.cfg.mode, wsUrl });
    await voice.startMic(mic);
    S.voiceOk = true;
    applyMicGate();
    setVoiceLine("Voice connected", "ok");
    return true;
  } catch (err) {
    console.warn("[voice]", err);
    S.voiceOk = false;
    S.voice?.close();
    S.voice = null;
    const e = /** @type {any} */ (err);
    const msg = e?.name === "NotAllowedError" ? "Microphone blocked. You can still type." : e?.message;
    setVoiceLine(msg || "Voice unavailable", "bad");
    if (e?.code === "login") {
      $("#btn-signin").hidden = false;
      toast(`Sign in with Hugging Face (top right) to talk with ${S.coach.name}. You can still type your answers.`, "info");
    }
    return false;
  }
}

/**
 * `?fakemic=1`: a silent synthetic microphone for testing without a real one.
 * `vivaFakeMic.play(url)` speaks an audio file into it.
 * @param {AudioContext} ctx
 */
function fakeMic(ctx) {
  const dest = ctx.createMediaStreamDestination();
  Object.assign(window, {
    vivaFakeMic: {
      dest,
      async play(/** @type {string} */ url) {
        const buf = await ctx.decodeAudioData(await (await fetch(url)).arrayBuffer());
        const src = ctx.createBufferSource();
        src.buffer = buf;
        src.connect(dest);
        src.start();
        return new Promise((r) => (src.onended = r));
      },
    },
  });
  return dest.stream;
}

/** @param {string} text @param {string} cls */
function setVoiceLine(text, cls) {
  $("#voice-status").textContent = text;
  $("#voice-line").className = `voice-line ${cls}`;
}

/** @param {RealtimeVoice} voice */
function wireVoice(voice) {
  const avatar = /** @type {Avatar} */ (S.avatar);
  voice.addEventListener("queue", (e) => setVoiceLine(`Waiting for a voice server… #${/** @type {any} */ (e).detail.position} in line`, ""));
  voice.addEventListener("response-started", (e) => {
    const id = /** @type {any} */ (e).detail.responseId;
    if (S.lastCheck && !S.lastCheck.replyId) S.lastCheck.replyId = id;
    if (S.echoAt && performance.now() - S.echoAt < 3000) {
      // The backend is answering the coach's own echo: drop the reply.
      S.dropped.add(id);
      S.echoAt = 0;
      voice.cancel();
      return;
    }
    S.responseActive = true;
    S.responseHadAudio = false;
    if (S.pendingAsk && !S.pendingAsk.replyId) S.pendingAsk.replyId = id;
    avatar.beginResponse(id);
    S.lineText.set(id, "");
  });
  voice.addEventListener("assistant-text", (e) => {
    const d = /** @type {any} */ (e).detail;
    const text = (S.lineText.get(d.responseId) || "") + d.delta;
    S.lineText.set(d.responseId, text);
    if (CALL_MARKUP.test(text) && !S.badResponses.has(d.responseId)) {
      // The model wrote its tool call as text: don't say it, redo the turn (see response-done).
      console.warn("[voice] tool call written as text:", text);
      S.badResponses.add(d.responseId);
      voice.cancel();
      S.avatar?.interrupt();
      subtitlesStop();
      return;
    }
    if (SUB.id === d.responseId) subtitlesUpdate(text);
  });
  voice.addEventListener("tool-call", (e) => {
    const d = /** @type {any} */ (e).detail;
    if (S.dropped.has(d.responseId)) {
      voice.sendToolOutput(d.callId, JSON.stringify({ status: "ignored: that was your own voice picked up by the microphone" }), false);
      return;
    }
    S.toolResponses.add(d.responseId);
    // Grading takes a moment: say "let's see" right away if the coach hasn't spoken.
    if (d.name === "check_answer" && !S.responseHadAudio && !avatar.playing) playFiller();
    runTool(d);
  });
  voice.addEventListener("visemes", (e) => {
    const d = /** @type {any} */ (e).detail;
    avatar.addVisemes(d.responseId, d.visemes);
  });
  voice.addEventListener("audio", (e) => {
    const d = /** @type {any} */ (e).detail;
    if (S.dropped.has(d.responseId)) return;
    if (!S.responseHadAudio) setCoachTalking(true);
    S.responseHadAudio = true;
    S.lineAudio.set(d.responseId, (S.lineAudio.get(d.responseId) || 0) + d.pcm.length / d.rate);
    avatar.feed(d.responseId, S.coach.quack ? inDuck(d.responseId, d.pcm) : d.pcm);
  });
  voice.addEventListener("response-done", (e) => {
    if (S.dropped.has(/** @type {any} */ (e).detail.responseId)) {
      voice.deleteItem(/** @type {any} */ (e).detail.responseId);
      return;
    }
    S.responseActive = false;
    avatar.endResponse();
    // Now the line's length in seconds is known: pace its subtitles to it.
    const id = /** @type {any} */ (e).detail.responseId;
    S.lineDone.add(id);
    const secs = S.lineAudio.get(id) || 0;
    if (id === SUB.id && secs > 0.5) SUB.cps = SUB.total / secs;
    const spoken = S.lineText.get(id);
    if (spoken) S.coachSaid = [...S.coachSaid.filter((x) => performance.now() - x.t < 30000), { t: performance.now(), text: spoken }];
    if (S.badResponses.has(id) && !S.toolResponses.has(id)) {
      // Drop the garbled reply from history (the model would copy it) and ask
      // again with a tool call required, once per student turn.
      voice.deleteItem(id);
      if (!S.retriedCall) {
        S.retriedCall = true;
        voice.respond(undefined, { tool_choice: "required" });
      }
      return;
    }
    if (S.redoReplies.delete(id)) {
      // Its audio was refused: ask for it again, in the fallback voice (a
      // question turn waiting on it waits on the new one instead).
      if (S.pendingAsk?.replyId === id) S.pendingAsk.replyId = "";
      voice.redo(id);
      return;
    }
    const ask = S.pendingAsk;
    if (ask && ask.replyId === id) {
      if (ask.run !== S.runId || S.phase !== "quiz" || asksQuestion(spoken || "", ask.question)) {
        // Gone, or the coach already asked it itself (e.g. after the verdict
        // was cut off and it answered what it heard): don't ask it twice.
        S.pendingAsk = null;
      } else if (/** @type {any} */ (e).detail.status === "completed" && spoken) {
        // The verdict is written (it is still being spoken): ask for the next
        // question now, so it is ready to play after the pause between turns.
        S.pendingAsk = null;
        voice.respond(ask.text);
      } else {
        // Cut off, or a tool call instead of words: ask after the coach's next spoken reply.
        ask.replyId = "";
      }
    }
    // Start recording fillers once the coach has said something (the reading-up line).
    if ((S.phase === "research" || S.phase === "quiz") && S.fillersFor !== voice) prepareFillers(voice);
    if (!S.responseHadAudio || !avatar.playing) scheduleCoachDone();
  });
  avatar.addEventListener("line-start", (e) => {
    const id = /** @type {any} */ (e).detail.responseId;
    subtitlesStart(S.lineText.get(id) || "", id);
  });
  avatar.addEventListener("playback", (e) => {
    // The clue for the last grade has been heard out: it stands.
    if (!(/** @type {any} */ (e).detail.playing) && S.lastCheck?.replyId && S.lineDone.has(S.lastCheck.replyId)) S.lastCheck = null;
    if (!(/** @type {any} */ (e).detail.playing) && !S.responseActive) scheduleCoachDone();
  });
  voice.addEventListener("speech-started", () => {
    // Echo only happens while the coach is talking; an answer that repeats the
    // question's words after it finished must not be mistaken for it.
    S.overCoach = S.coachTalking;
    if (S.lastCheck) {
      // Talking over the clue right away means they hadn't finished; once
      // they've heard a good part of it, the grade stands.
      const heard = S.lastCheck.replyId && S.avatar?.heardMs ? S.avatar.heardMs(S.lastCheck.replyId) : 0;
      if (heard < 1500) S.turnChain = S.turnChain.then(retractCheck);
      else S.lastCheck = null;
    }
    if (S.coachTalking && canBargeIn()) bargeIn();
    if (S.phase !== "quiz") return;
    S.partial = "";
    if ($("#verdict").classList.contains("previous")) hideVerdict();
    setMic("hearing", "Hearing you…", "Pause when you're done");
    avatar.listen();
  });
  voice.addEventListener("user-partial", (e) => {
    if (S.phase !== "quiz") return;
    S.partial += /** @type {any} */ (e).detail.delta;
    $("#answer-text").innerHTML = `<span class="partial">${escapeHtml(S.partial)}</span>`;
  });
  voice.addEventListener("user-snapshot", (e) => {
    if (S.phase !== "quiz") return;
    S.snap.text = /** @type {any} */ (e).detail.transcript;
    if (S.snap.text) $("#answer-text").innerHTML = `<span class="partial">${escapeHtml(S.snap.text)}</span>`;
    maybeSpeculate();
  });
  voice.addEventListener("user-final", (e) => {
    S.snap.text = "";
    S.snap.sent = "";
    const text = /** @type {any} */ (e).detail.transcript;
    if (S.overCoach && isEcho(text)) {
      // The mic picked up the coach itself: forget it, and the reply to it.
      console.warn("[voice] ignoring the coach's own voice:", text);
      voice.deleteItemId(/** @type {any} */ (e).detail.itemId);
      S.echoAt = performance.now();
      if (voice.busy) voice.cancel();
      if (S.duplex !== "half") {
        setDuplex("half");
        toast(`${S.coach.name} can hear itself through your speakers, so it won't listen while it talks. Use headphones to be able to interrupt.`, "info");
      }
      if (S.phase === "quiz") setMicIdle();
      return;
    }
    if (S.phase !== "quiz" || !text) {
      if (S.phase === "quiz") setMicIdle();
      return;
    }
    // The coach decides what to do with it; grade it early in case it's an answer.
    S.retriedCall = false;
    S.lastFinalAt = performance.now();
    S.heard.push(text);
    $("#answer-text").textContent = text;
    prefetchGrade(answerSoFar());
    setMic("thinking", `${S.coach.name} is thinking…`, "");
  });
  voice.addEventListener("mic-level", (e) => {
    const rms = /** @type {any} */ (e).detail.rms;
    probeEcho(/** @type {any} */ (e).detail.raw);
    if (rms > 0.02) S.snap.lastLoud = performance.now();
    else if (S.snap.text) maybeSpeculate();
    $("#mic-ring").style.setProperty("--lvl", String(0.9 + Math.min(0.3, rms * 4)));
  });
  voice.addEventListener("voice-rejected", (e) => {
    // The speech server doesn't have this coach's voice: switch to its
    // fallback and say the line again once the silent reply ends.
    const d = /** @type {any} */ (e).detail;
    const fallback = /** @type {any} */ (S.coach).fallbackVoice;
    if (!fallback || d.voice === fallback || S.cfg.voice) return;
    console.warn(`[voice] ${d.voice} is not available here; switching to ${fallback}`);
    voice.setVoice(fallback);
    S.redoReplies.add(d.responseId);
  });
  voice.addEventListener("error", (e) => {
    const d = /** @type {any} */ (e).detail;
    if (d.code === "closed") {
      S.voiceOk = false;
      toast("The voice connection dropped. Keep typing, or start a new quiz to reconnect.");
      setMic("off", "Voice offline", "Type your answers below");
    }
  });
}

/**
 * Grade early: once the student has gone quiet and the backend has shared the
 * pause's transcript, the coach server starts grading it while the backend
 * waits out its reopen grace. The authoritative transcript reuses the result
 * if it matches; if the student keeps talking, the guess is simply unused.
 */
const SPECULATE = !new URLSearchParams(location.search).has("nospec");

function maybeSpeculate() {
  if (!SPECULATE) return;
  const text = S.snap.text;
  if (!text || text === S.snap.sent || S.phase !== "quiz" || !S.game || S.coachTalking) return;
  if (performance.now() - S.snap.lastLoud < 250) return;
  S.snap.sent = text;
  prefetchGrade(answerSoFar(text));
}

/**
 * The answer check_answer grades: what the student said since the last grade
 * (an answer with pauses arrives in pieces; the grader ignores small talk).
 * @param {string} [pending]
 */
function answerSoFar(pending) {
  return [...S.heard, ...(pending ? [pending] : [])].slice(-4).join(" ").slice(-600);
}

/** @param {string} text */
function prefetchGrade(text) {
  if (!SPECULATE || !text || !S.game) return;
  fetch(`api/game/${S.game.game_id}/prefetch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ transcript: text }),
  }).catch(() => {});
}

/**
 * Echo check. The coach's voice plays through Web Audio, which the browser's
 * echo canceller doesn't see, so on loudspeakers the mic hears the coach and
 * would interrupt it. Until this check is done, the mic is muted while the
 * coach talks; meanwhile its level is compared with the coach's: a quiet mic
 * (headphones) or one that doesn't follow the coach's voice turns barge-in
 * on, one that tracks it (echo) keeps the mic muted while the coach talks.
 */
const PROBE = { mic: /** @type {number[]} */ ([]), play: /** @type {number[]} */ ([]) };
const PROBE_CHUNKS = 50; // 2 s of the coach talking

/** @param {number} micRms */
function probeEcho(micRms) {
  if (S.duplex !== "probe" || !S.coachTalking) return;
  const play = S.avatar?.outputLevel ? S.avatar.outputLevel() : 0;
  PROBE.mic.push(micRms);
  PROBE.play.push(play);
  const audible = PROBE.play.filter((x) => x > 0.01).length;
  if (audible < PROBE_CHUNKS) return;
  const micMean = PROBE.mic.reduce((a, x) => a + x, 0) / PROBE.mic.length;
  let corr = 0;
  if (micMean >= 0.006) {
    // Best correlation of the two loudness envelopes, mic 0-240 ms behind.
    for (let lag = 0; lag <= 6; lag++) corr = Math.max(corr, pearson(PROBE.mic.slice(lag), PROBE.play.slice(0, PROBE.play.length - lag)));
  }
  const echo = micMean >= 0.006 && corr > 0.5;
  console.info(`[voice] echo check: mic ${micMean.toFixed(4)}, correlation ${corr.toFixed(2)} -> ${echo ? "echo" : "clear"}`);
  setDuplex(echo ? "half" : "full");
  if (echo) toast(`${S.coach.name} can hear itself through your speakers, so it won't listen while it talks. Use headphones to be able to interrupt.`, "info");
}

/** @param {number[]} a @param {number[]} b */
function pearson(a, b) {
  const n = Math.min(a.length, b.length);
  if (n < 10) return 0;
  const ma = a.slice(0, n).reduce((x, y) => x + y, 0) / n;
  const mb = b.slice(0, n).reduce((x, y) => x + y, 0) / n;
  let sab = 0;
  let sa = 0;
  let sb = 0;
  for (let i = 0; i < n; i++) {
    sab += (a[i] - ma) * (b[i] - mb);
    sa += (a[i] - ma) ** 2;
    sb += (b[i] - mb) ** 2;
  }
  return sa && sb ? sab / Math.sqrt(sa * sb) : 0;
}

/** @param {"probe" | "full" | "half"} mode */
function setDuplex(mode) {
  S.duplex = mode;
  PROBE.mic = [];
  PROBE.play = [];
  applyMicGate();
  if (S.coachTalking && S.phase === "quiz") setCoachTalking(true);
}

/** @param {string} text */
const wordsOf = (text) =>
  text
    .toLowerCase()
    .replace(/\u2019/g, "'")
    .replace(/[^a-z0-9' ]+/g, " ")
    .split(/\s+/)
    .filter(Boolean);

/**
 * A transcript that repeats, in order, mostly words the coach just said is the
 * coach's own voice coming back through the mic, not the student.
 * @param {string} text
 */
function isEcho(text) {
  const said = wordsOf(text);
  if (said.length < 3) return false;
  const now = performance.now();
  const coach = wordsOf(S.coachSaid.filter((x) => now - x.t < 30000).map((x) => x.text).join(" ") + " " + (S.lineText.get(SUB.id) || ""));
  if (!coach.length) return false;
  // Longest common subsequence of words, relative to the transcript.
  let prev = new Array(coach.length + 1).fill(0);
  for (const w of said) {
    const cur = [0];
    for (let j = 1; j <= coach.length; j++) cur[j] = w === coach[j - 1] ? prev[j - 1] + 1 : Math.max(prev[j], cur[j - 1]);
    prev = cur;
  }
  return prev[coach.length] / said.length >= 0.75;
}

// A tool call the model wrote out as text instead of calling it.
const CALL_MARKUP = /<\s*\|?\s*(?:tool_call|call)\b|\bcall:(?:check_answer|give_hint|skip_question|end_quiz)\b/i;
// Said while the grader works, so they must not hint at the verdict. Each
// one is recorded per session in the coach's voice; with 40 of them, picked
// least-played first, a repeat within a quiz is rare. All 40 came out word for
// word in both voices on the dev stack (Gemma 4 31B), checked with Whisper.
const FILLER_LINES = [
  "Let's see.",
  "Okay, let me check.",
  "Hmm, let's see.",
  "One moment.",
  "Okay, one second.",
  "Let me check that.",
  "Alright, let's see.",
  "Right, let me see.",
  "Okay, let's check.",
  "Give me a second.",
  "Let me think.",
  "Hmm, let me check.",
  "Alright, checking that.",
  "Let me see here.",
  "Okay, hang on.",
  "Just a second.",
  "Alright, one moment.",
  "Let's check that.",
  "Okay, let me see.",
  "Hmm, one second.",
  "Let me look at that.",
  "Okay, let me think.",
  "Alright, let me check.",
  "Hang on a second.",
  "Let me just check.",
  "Okay, let's see here.",
  "Hmm, let me see.",
  "Hold on, let me check.",
  "Let me check my notes.",
  "Okay, checking my notes.",
  "Let's find out.",
  "Okay, let's find out.",
  "Okay, let me take a look.",
  "Let me double-check.",
  "Okay, give me a sec.",
  "Checking now.",
  "Let me have a look.",
  "Okay, let's see what we've got.",
  "Right, one second.",
  "Okay, let me look.",
];

/**
 * A recording must not hold up a reply: only while the backend has nothing
 * to do, the student isn't talking and no tool is running. That is during
 * research, and in the quiz while the coach's line is still playing here
 * (the backend is done with it, and the student isn't due to answer yet).
 * @param {RealtimeVoice} voice
 */
const canRecordFiller = (voice) =>
  !voice.busy && !voice.speaking && !S.toolsPending && (S.phase === "research" || (S.phase === "quiz" && S.coachTalking));

/** Record the fillers once per voice session, a line at a time. @param {RealtimeVoice} voice */
async function prepareFillers(voice) {
  S.fillersFor = voice;
  // Recordings from an earlier call are in the same voice (a coach change
  // reloads the page): only record the lines still missing.
  const have = new Set(S.fillers.map((f) => f.line));
  // A different order each session, so the first ones ready aren't always the same.
  const todo = FILLER_LINES.filter((line) => !have.has(line));
  for (let i = todo.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i + 1));
    [todo[i], todo[j]] = [todo[j], todo[i]];
  }
  let failures = 0;
  while (todo.length && failures < 10) {
    while (!canRecordFiller(voice)) {
      await sleep(250);
      if (S.voice !== voice) return;
    }
    const line = /** @type {string} */ (todo.shift());
    const rec = await voice.synthesize(line);
    if (S.voice !== voice) return;
    if (!rec) {
      // Refused, or cut off because the student started talking: later.
      todo.push(line);
      failures++;
    } else if (wordsOf(rec.text).join(" ") === wordsOf(line).join(" ")) {
      S.fillers.push({ pcm: rec.pcm, plays: 0, line });
    } else {
      // Keep it only if the coach said that line (a model once "answered" the
      // filler with "Take your time." and that played after every answer).
      console.warn("[voice] filler not recorded as written:", line, "->", rec.text);
    }
  }
}

function playFiller() {
  const avatar = S.avatar;
  if (!avatar || !S.fillers.length) return;
  // The least played so far, never the one just heard.
  const pool = S.fillers.length > 1 ? S.fillers.filter((f) => f !== S.lastFiller) : S.fillers;
  const least = Math.min(...pool.map((f) => f.plays));
  const ties = pool.filter((f) => f.plays === least);
  const filler = ties[Math.floor(Math.random() * ties.length)];
  filler.plays++;
  S.lastFiller = filler;
  const id = `filler-${performance.now()}`;
  avatar.beginResponse(id);
  avatar.feed(id, S.coach.quack ? (filler.quacks ??= quackify(filler.pcm)) : filler.pcm);
  avatar.endResponse();
  setCoachTalking(true);
}

/** The student talked over the coach: stop the voice now and keep history to what they heard. */
function bargeIn() {
  const id = SUB.id;
  const heard = id && S.avatar?.heardMs ? S.avatar.heardMs(id) : -1;
  S.avatar?.interrupt();
  // The backend cancels a reply still being generated by itself; a finished
  // one that was still playing here gets cut to what was heard.
  if (id && heard >= 0 && S.lineDone.has(id)) S.voice?.truncate(id, heard);
  subtitlesStop();
  setCoachTalking(false);
}

function scheduleCoachDone() {
  clearTimeout(S.unmuteTimer);
  S.unmuteTimer = window.setTimeout(() => {
    if (!S.responseActive && !S.avatar?.playing && !S.voice?.replying) {
      setCoachTalking(false);
      subtitlesStop(S.phase === "results" ? 6000 : 3500);
    }
  }, 350);
}

/** @param {boolean} on */
function setCoachTalking(on) {
  S.coachTalking = on;
  applyMicGate();
  if (S.phase !== "quiz") return;
  if (on) setMic("speaking", `${S.coach.name} is talking`, canBargeIn() ? "Talk over to interrupt" : "Your turn is next");
  else setMicIdle();
}

function setMicIdle() {
  if (!S.voiceOk) setMic("off", "Voice offline", "Type your answer below");
  else setMic("listening", "Your turn", `Answer out loud, or just talk to ${S.coach.name}`);
}

function applyMicGate() {
  S.voice?.setMuted(S.coachTalking && !(S.bargeIn && S.duplex === "full"));
}

const canBargeIn = () => S.bargeIn && S.duplex === "full";

/** @param {string} state @param {string} title @param {string} sub */
function setMic(state, title, sub) {
  $("#mic").dataset.state = state;
  $("#mic-title").textContent = title;
  $("#mic-sub").textContent = sub;
}

/** Without a voice connection, the coach's words appear as captions. */
function say(/** @type {string} */ text) {
  if (text && !(S.voice && S.voiceOk)) showCaption(text);
}

/**
 * Subtitles: the line is cut into sentence groups and advanced at the voice's
 * pace (characters per second, re-estimated once the line's audio length is known).
 */
const SUB = { id: "", chunks: /** @type {string[]} */ ([]), ends: /** @type {number[]} */ ([]), idx: -1, total: 0, cps: 14, playAt: 0, timer: 0 };

/** @param {string} text @param {string} [id] response id, to pace by its audio length */
function subtitlesStart(text, id = "") {
  Object.assign(SUB, { id, idx: -1, playAt: performance.now() });
  subtitlesUpdate(text);
  clearInterval(SUB.timer);
  SUB.timer = window.setInterval(() => {
    if (!SUB.playAt) return;
    const chars = ((performance.now() - SUB.playAt) / 1000) * SUB.cps;
    let i = SUB.ends.findIndex((end) => chars < end);
    if (i < 0) i = SUB.chunks.length - 1;
    if (i !== SUB.idx) {
      SUB.idx = i;
      showCaption(SUB.chunks[i]);
    }
  }, 120);
}

/** (Re)cut the line into caption chunks; the text keeps growing while the coach speaks. @param {string} text */
function subtitlesUpdate(text) {
  const sentences = text.match(/[^.!?]+(?:[.!?]+["')\]]*|$)\s*/g) || [text];
  const chunks = [];
  let cur = "";
  for (const sentence of sentences) {
    if (cur && (cur + sentence).length > 110) {
      chunks.push(cur.trim());
      cur = "";
    }
    cur += sentence;
  }
  if (cur.trim()) chunks.push(cur.trim());
  let acc = 0;
  const ends = chunks.map((c) => (acc += c.length + 1));
  const secs = S.lineDone.has(SUB.id) ? S.lineAudio.get(SUB.id) || 0 : 0;
  Object.assign(SUB, { chunks, ends, total: acc, cps: secs > 0.5 ? acc / secs : 14 });
  if (SUB.idx < 0 && chunks.length) {
    SUB.idx = 0;
    showCaption(chunks[0]);
  }
}

function subtitlesStop(delay = 0) {
  clearInterval(SUB.timer);
  hideCaption(delay);
}

let captionTimer = 0;
/** @param {string} text */
function showCaption(text) {
  clearTimeout(captionTimer);
  $("#caption-text").textContent = text;
  const el = $("#caption");
  el.hidden = false;
  el.style.animation = "none";
  void el.offsetWidth;
  el.style.animation = "";
}
function hideCaption(delay = 0) {
  clearTimeout(captionTimer);
  captionTimer = window.setTimeout(() => ($("#caption").hidden = true), delay);
}

// ── Quiz turns ───────────────────────────────────────────────────────────

const BUTTON_WORDS = {
  hint: "Can I get a hint?",
  repeat: "Can you repeat the question?",
  skip: "Let's skip this one.",
  stop: "Let's end the quiz here.",
};

/**
 * A typed answer or a button. With voice, it goes to the coach like speech
 * (the coach then calls the grader); without, straight to the grader.
 * @param {string} text @param {string} [intent]
 */
function submitTurn(text, intent) {
  if (S.phase !== "quiz" || !S.game) return;
  if (S.voice && S.voiceOk) {
    if (S.coachTalking) bargeIn();
    const words = intent ? BUTTON_WORDS[/** @type {keyof typeof BUTTON_WORDS} */ (intent)] || intent : text;
    if (!intent) {
      S.heard.push(text);
      $("#answer-text").textContent = text;
      prefetchGrade(answerSoFar());
    }
    S.voice.sendText(words);
    return;
  }
  S.turnChain = S.turnChain.then(() => doTurn(text, intent)).catch((err) => {
    console.error(err);
    if (isExpired(err)) return quizExpired();
    toast(err.message || "Something went wrong.");
    setMicIdle();
  });
}

/** @param {string} text @param {string} [intent] */
async function doTurn(text, intent) {
  const game = S.game;
  if (!game || game.state?.finished) return;
  if (S.coachTalking && (intent || S.bargeIn)) {
    S.avatar?.interrupt();
    subtitlesStop();
  }
  if (text) $("#answer-text").textContent = text;
  if ($("#verdict").classList.contains("previous")) hideVerdict();
  $("#answer-box").classList.add("grading");
  setMic("thinking", "Checking…", `${S.coach.name} is listening to your answer`);
  if (!intent) S.avatar?.think();

  const out = await postJson(`api/game/${game.game_id}/turn`, { transcript: text, intent: intent || null });
  if (S.game !== game) return;
  $("#answer-box").classList.remove("grading");
  handleOutcome(out);
}

/**
 * The student went on talking before hearing the clue for what they had said:
 * it was half an answer. Undo that grade (the try doesn't count), take the call
 * out of the coach's history, and grade the halves together next time.
 */
async function retractCheck() {
  const check = S.lastCheck;
  S.lastCheck = null;
  if (!check || !S.game || !S.voice) return;
  S.voice.withdrawCall(check.callId, check.itemId);
  S.heard = [...check.graded, ...S.heard];
  try {
    const out = await postJson(`api/game/${S.game.game_id}/retract`, {});
    if (out.retracted) {
      S.voice.configure({ instructions: out.voice.instructions });
      updateHud(out.state);
      updateStakes(out.state);
      hideVerdict();
    }
  } catch (err) {
    console.warn("[voice] retract failed", err);
    if (isExpired(err)) quizExpired();
  }
}
const TOOL_INTENTS = { check_answer: null, give_hint: "hint", skip_question: "skip", end_quiz: "stop" };
const SETTLE_MS = 600;

/**
 * The coach called a grader tool: run it, update the screen, and hand the
 * result back so the coach can tell the student.
 * @param {{ callId: string, name: string, args: any }} call
 */
function runTool(call) {
  S.toolsPending++;
  S.turnChain = S.turnChain
    .then(async () => {
      const game = S.game;
      const voice = S.voice;
      if (!voice) return;
      if (!game || !(call.name in TOOL_INTENTS) || game.state?.finished) {
        voice.sendToolOutput(call.callId, JSON.stringify({ error: "No quiz question is open right now." }));
        return;
      }
      const intent = TOOL_INTENTS[/** @type {keyof typeof TOOL_INTENTS} */ (call.name)];
      if (call.name === "check_answer") {
        // The student may only have paused: if they start talking again within
        // a moment, don't grade the fragment (it would cost them a try).
        await sleep(SETTLE_MS);
        if (voice.speaking || voice.lastSpeechStart > S.lastFinalAt) {
          // Take the call back out of the conversation: the model then sees the
          // whole answer as if it had waited, not a note that the student
          // "kept talking" (which it answered with "take your time").
          voice.deleteItemId(call.itemId);
          return;
        }
      }
      // Grade the student's own words, not the coach's paraphrase of them.
      let transcript = "";
      /** @type {string[]} */
      let graded = [];
      if (call.name === "check_answer") {
        transcript = answerSoFar() || String(call.args?.answer || "") || "(no answer)";
        graded = S.heard;
        S.heard = [];
      }
      $("#answer-box").classList.add("grading");
      setMic("thinking", "Checking…", `${S.coach.name} is checking your answer`);
      if (!intent) S.avatar?.think();
      let out;
      try {
        out = await postJson(`api/game/${game.game_id}/turn`, { transcript, intent });
      } catch (err) {
        if (isExpired(err)) {
          voice.sendToolOutput(call.callId, JSON.stringify({ error: "The quiz was reset because the app restarted.", next: `Say exactly: "${RESET_LINE}" Then stop.` }));
          quizExpired();
          return;
        }
        voice.sendToolOutput(call.callId, JSON.stringify({ error: "The grader is unavailable.", next: "Ask them to say their answer again." }));
        throw err;
      } finally {
        $("#answer-box").classList.remove("grading");
      }
      if (S.game !== game) return;
      if (call.name === "check_answer" && out.retry) {
        S.lastCheck = { callId: call.callId, itemId: call.itemId, graded, sentAt: performance.now(), replyId: "" };
        // They already went on while it was being graded: take it back now.
        if (voice.speaking || voice.lastSpeechStart > S.lastFinalAt) {
          await retractCheck();
          return;
        }
      } else if (call.name === "check_answer") {
        S.lastCheck = null;
      }
      handleOutcome(out);
      voice.configure({ instructions: out.voice.instructions });
      S.pendingAsk = out.voice.ask ? { text: out.voice.ask, question: out.question?.question || "", run: S.runId, replyId: "" } : null;
      voice.sendToolOutput(call.callId, out.voice.output);
    })
    .catch((err) => {
      console.error(err);
      toast(err.message || "Something went wrong.");
      setMicIdle();
    })
    .finally(() => S.toolsPending--);
}

/** @param {any} out */
function handleOutcome(out) {
  const st = out.state;
  const avatar = S.avatar;
  if (out.retry || out.hint || out.clue) {
    // Still on this question: show the coach's clue, never the answer.
    showClue(out);
    avatar?.react(out.retry ? "clue" : "hint");
  } else if (out.verdict) {
    showVerdict(out);
    avatar?.react(out.verdict, { streak: st?.streak });
    if (out.points > 0) pop(`+${out.points}`, out.multiplier > 1 ? `streak ×${out.multiplier.toFixed(1)}` : "", out.verdict === "correct");
    if (out.verdict === "correct" && (st?.streak ?? 0) >= 3) confetti({ count: 60 });
  }
  if (st) {
    updateHud(st);
    if (!out.reveal) updateStakes(st);
  }

  say(out.say);

  if (out.finished) {
    S.game.state = st;
    S.game.summary = out.summary;
    setTimeout(() => showResults(out.summary), out.verdict ? 1600 : 400);
    return;
  }
  if (out.question && S.question && out.question.index !== S.question.index) {
    // Show the next question once the coach moves on, but keep the verdict
    // card (labelled with the previous question) until the student answers.
    S.question = out.question;
    setTimeout(() => {
      if (S.question === out.question) {
        renderQuestion(out.question);
        resetAnswer(true);
      }
    }, 2600);
  }
  if (!S.voiceOk) setMicIdle();
}

/** @param {any} q */
function renderQuestion(q) {
  if (!q) return;
  const [label, cls] = LEVELS[/** @type {1|2|3} */ (q.difficulty)] || LEVELS[2];
  $("#q-count").textContent = `Question ${q.index + 1} of ${q.total}`;
  const level = $("#q-level");
  level.textContent = label;
  level.className = `pill ${cls}`;
  $("#q-points").textContent = `${q.points} pts`;
  $("#q-attempt").hidden = true;
  $("#btn-hint").toggleAttribute("disabled", !q.has_hint);
  const card = $("#q-card");
  card.style.animation = "none";
  void card.offsetWidth;
  card.style.animation = "";
  $("#q-text").textContent = q.question;
  renderDots();
}

function renderDots() {
  const st = S.lastState;
  const q = S.question;
  if (!st) return;
  const dots = $("#q-dots");
  dots.innerHTML = "";
  for (let i = 0; i < st.total; i++) {
    const dot = document.createElement("i");
    const r = (st.results || [])[i];
    if (r && r.verdict !== "pending") dot.className = r.verdict;
    else if (q && i === q.index) dot.className = "current";
    dots.append(dot);
  }
}

/** @param {boolean} [keepVerdict] keep the previous question's verdict visible */
function resetAnswer(keepVerdict = false) {
  S.partial = "";
  $("#answer-text").innerHTML = `<span class="muted">Answer out loud, any time. You can cut ${S.coach.name} off.</span>`;
  $("#answer-box").classList.remove("grading");
  if (keepVerdict && !$("#verdict").hidden) {
    $("#verdict").classList.add("previous");
    $("#verdict").dataset.label = `Question ${S.question.index} result`;
  } else {
    hideVerdict();
  }
  if (!S.coachTalking) setMicIdle();
}

function hideVerdict() {
  $("#verdict").hidden = true;
  $("#verdict").classList.remove("previous");
}

const VERDICT_LABEL = { correct: "Correct", partial: "Partly there", incorrect: "Not quite", skipped: "Skipped" };

/**
 * Points still on the table for the current question (tries and hints cost).
 * @param {any} st
 */
function updateStakes(st) {
  const q = S.question;
  if (!q) return;
  const factor = st.attempt_factor ?? 1;
  $("#q-points").textContent = `${Math.round(q.points * factor * (st.hint_used ? 0.8 : 1))} pts`;
  const pill = $("#q-attempt");
  pill.hidden = (st.attempt ?? 1) <= 1;
  pill.textContent = `Try ${st.attempt} of ${st.max_attempts}`;
}

const CLUE_LABEL = { partial: "Almost there", incorrect: "Not yet", stuck: "Let's work it out" };

/** @param {any} out */
function showClue(out) {
  const v = $("#verdict");
  v.hidden = false;
  v.classList.remove("previous");
  v.dataset.v = "clue";
  $("#verdict-chip").textContent = out.retry
    ? CLUE_LABEL[/** @type {keyof typeof CLUE_LABEL} */ (out.verdict)] || "Keep going"
    : "Hint";
  $("#verdict-points").textContent = !out.retry ? "" : out.attempts_left === 0 ? "Last try" : `${out.attempts_left + 1} tries left`;
  $("#verdict-clue").hidden = false;
  $("#verdict-clue").textContent = out.clue || out.say;
  $("#reveal").hidden = true;
}

/** @param {any} out */
function showVerdict(out) {
  const v = $("#verdict");
  v.hidden = false;
  v.classList.remove("previous");
  v.dataset.v = out.verdict;
  $("#verdict-chip").textContent = VERDICT_LABEL[/** @type {keyof typeof VERDICT_LABEL} */ (out.verdict)] || out.verdict;
  $("#verdict-points").textContent = out.points ? `+${out.points}` : "+0";
  $("#verdict-clue").hidden = true;
  const reveal = out.reveal;
  $("#reveal").hidden = !reveal;
  if (reveal) {
    $("#reveal-answer").textContent = reveal.answer;
    const list = $("#reveal-points");
    list.innerHTML = "";
    // The points the answer needs, then the optional ones: an unticked optional
    // point is extra detail, not something the student missed.
    const required = reveal.required || reveal.key_points.map((/** @type {string} */ _p, /** @type {number} */ i) => i);
    const item = (/** @type {number} */ i, /** @type {string} */ cls) => {
      const li = document.createElement("li");
      li.textContent = reveal.key_points[i];
      li.className = reveal.points_hit.includes(i) ? "hit" : cls;
      list.append(li);
    };
    required.forEach((/** @type {number} */ i) => item(i, ""));
    const extra = reveal.key_points.map((/** @type {string} */ _p, /** @type {number} */ i) => i).filter((/** @type {number} */ i) => !required.includes(i));
    if (extra.length) {
      const head = document.createElement("li");
      head.className = "kp-head";
      head.textContent = "Also worth knowing";
      list.append(head);
      extra.forEach((i) => item(i, "extra"));
    }
  }
}

let shownScore = 0;
/** @param {any} st @param {boolean} [instant] */
function updateHud(st, instant = false) {
  S.lastState = st;
  const target = st.score;
  const el = $("#hud-score");
  if (instant) {
    shownScore = target;
    el.textContent = String(target);
  } else {
    const from = shownScore;
    const t0 = performance.now();
    const tick = (/** @type {number} */ now) => {
      const k = Math.min(1, (now - t0) / 700);
      shownScore = Math.round(from + (target - from) * (1 - Math.pow(1 - k, 3)));
      el.textContent = String(shownScore);
      if (k < 1) requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  $("#hud-streak-n").textContent = String(st.streak);
  $("#hud-mult").textContent = `×${(st.multiplier || 1).toFixed(1)}`;
  $("#hud-streak").dataset.level = String(st.streak >= 5 ? 3 : st.streak >= 3 ? 2 : st.streak >= 1 ? 1 : 0);
  renderDots();
}

/** @param {string} big @param {string} small @param {boolean} good */
function pop(big, small, good) {
  const el = document.createElement("div");
  el.className = `pop ${good ? "good" : ""}`;
  el.innerHTML = `${escapeHtml(big)}${small ? `<small>${escapeHtml(small)}</small>` : ""}`;
  $("#pop-layer").append(el);
  setTimeout(() => el.remove(), 1500);
}

// ── Results ──────────────────────────────────────────────────────────────

/** @param {any} summary */
async function showResults(summary) {
  if (!summary) return;
  setPhase("results");
  $("#r-call").hidden = true;
  if (S.voice) endCallWhenDone(S.runId);
  const game = S.game;
  $("#r-topic").textContent = `${S.pack.emoji} ${S.pack.title}${game.practice ? " · practice" : ""}`;
  $("#r-rank-icon").textContent = summary.rank.icon;
  $("#r-rank").textContent = summary.rank.title;
  countUp($("#r-score"), summary.score);
  $("#r-correct").textContent = `${summary.correct}/${summary.total}`;
  $("#r-streak").textContent = String(summary.best_streak);
  const s = summary.duration_s;
  $("#r-time").textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
  const badges = $("#r-badges");
  badges.innerHTML = "";
  summary.badges.forEach((/** @type {any} */ b, /** @type {number} */ i) => {
    const el = document.createElement("span");
    el.className = "badge";
    el.style.animationDelay = `${0.3 + i * 0.15}s`;
    el.textContent = `${b.icon} ${b.label}`;
    badges.append(el);
  });
  $("#btn-drill").hidden = !summary.missed.length;
  $("#r-placement").hidden = true;
  $("#r-report").innerHTML = '<div class="report-loading"><div class="ring small"></div> Writing your coaching notes…</div>';
  renderReview(summary.review);
  $("#r-board-topic").textContent = S.pack.title;
  if (summary.accuracy >= 0.6) {
    confetti({ count: 160 });
    S.avatar?.celebrate();
  }

  let report;
  try {
    report = await postJson(`api/game/${game.game_id}/report`, {});
  } catch (err) {
    $("#r-report").textContent = "Couldn't load the coaching notes.";
    return;
  }
  if (S.game !== game) return;
  renderReport(report.coaching);
  const pl = report.placement;
  if (pl) {
    $("#r-placement").hidden = false;
    $("#r-placement").textContent = `#${pl.topic_rank} on ${S.pack.title} · #${pl.global_rank} overall`;
  } else if (game.practice) {
    $("#r-placement").hidden = false;
    $("#r-placement").textContent = "Practice round: not counted on the leaderboard";
  }
  say(report.coaching.say);
  const rows = await fetchBoard(S.pack.slug, "all", 10);
  renderBoard($("#r-board"), rows, { me: game.player });
}

/** @param {any} c */
function renderReport(c) {
  const el = $("#r-report");
  const list = (/** @type {string[]} */ items) => `<ul>${items.map((x) => `<li>${escapeHtml(x)}</li>`).join("")}</ul>`;
  el.innerHTML = `<h4>${escapeHtml(c.headline || "Coaching notes")}</h4>${
    c.strengths?.length ? `<div class="label">You know</div>${list(c.strengths)}` : ""
  }${c.review?.length ? `<div class="label">Review next</div>${list(c.review)}` : ""}`;
}

/** @param {any[]} review */
function renderReview(review) {
  const ol = $("#r-review");
  ol.innerHTML = "";
  for (const r of review) {
    const li = document.createElement("li");
    li.className = r.verdict;
    const required = r.required || r.key_points.map((/** @type {string} */ _p, /** @type {number} */ i) => i);
    const missed = r.key_points.filter((/** @type {string} */ _p, /** @type {number} */ i) => required.includes(i) && !r.points_hit.includes(i));
    li.innerHTML = `<span class="rp">${r.points ? `+${r.points}` : ""}</span><div class="rq">${escapeHtml(r.question)}</div>
      <div class="ra">${escapeHtml(r.answer)}</div>
      ${r.your_answer ? `<div class="ry">You: “${escapeHtml(r.your_answer)}”</div>` : ""}
      ${r.verdict !== "correct" && missed.length ? `<div class="ra">Missing: ${escapeHtml(missed.join("; "))}</div>` : ""}`;
    ol.append(li);
  }
}

/** @param {HTMLElement} el @param {number} target */
function countUp(el, target) {
  const t0 = performance.now();
  const tick = (/** @type {number} */ now) => {
    const k = Math.min(1, (now - t0) / 1400);
    el.textContent = String(Math.round(target * (1 - Math.pow(1 - k, 3))));
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

// ── Utils ────────────────────────────────────────────────────────────────

/** @param {string} url @param {any} body */
async function postJson(url, body) {
  const resp = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) throw Object.assign(new Error(data.detail || `Request failed (${resp.status})`), { status: resp.status });
  return data;
}

/** @param {string} s */
function escapeHtml(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c] || c);
}

const sleep = (/** @type {number} */ ms) => new Promise((r) => setTimeout(r, ms));

let toastTimer = 0;
/** @param {string} msg @param {string} [kind] */
function toast(msg, kind = "") {
  const el = $("#toast");
  el.textContent = msg;
  el.className = `toast ${kind}`;
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => (el.hidden = true), 6000);
}

// Debug handle for the console and automated checks.
Object.assign(window, { viva: S, vivaSubmit: submitTurn });

boot();
