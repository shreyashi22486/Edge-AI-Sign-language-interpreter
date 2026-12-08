// Sanket · संकेत: browser side.
// Camera frames go to the local server over a WebSocket (one frame in flight at a
// time); the server answers with the hand skeleton, the prediction and, once a
// sign is held, the committed phrase in English and Hindi.

const HAND_BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
                    [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];
const FINGERTIPS = [4, 8, 12, 16, 20];
const PALM = [0, 1, 5, 9, 13, 17];
const RING_LENGTH = 113.1;
const CAPTURE_WIDTH = 640;
const MAX_FPS = 24;
const NONE_LABEL = { en: "No sign (relaxed hand)", hi: "कोई संकेत नहीं" };

const $ = (id) => document.getElementById(id);
const state = {
  signs: [], byId: {}, noneId: "none", recordTarget: 120,
  ws: null, inFlight: false, lastSend: 0, frameTimes: [],
  history: [], speakMode: localStorage.getItem("sanket.speak") || "off",
  recording: null, cameraOn: false, view: "translate",
  board: { last: 0, console: [], seq: 0, commitUntil: 0, live: false,
           lcd: { phrase: "", phraseSince: 0, live: "", lastFrame: 0, anyFrame: false } },
  boardStatus: null,
};

// --------------------------------------------------------------------- setup
const stageFragment = $("stage-template").content.cloneNode(true);
$("slot-translate").appendChild(stageFragment);
const video = $("video");
const overlay = $("overlay");
const overlayCtx = overlay.getContext("2d");
const captureCanvas = document.createElement("canvas");
const captureCtx = captureCanvas.getContext("2d");

init();

async function init() {
  bindUi();
  const data = await (await fetch("/api/signs")).json();
  state.signs = data.signs;
  state.noneId = data.none_id;
  state.recordTarget = data.record_target;
  state.signs.forEach((s) => (state.byId[s.id] = s));
  renderSignGrid();
  renderTeachList();
  updateModelChip(data.model);
  refreshRecordings();
  setSpeakMode(state.speakMode);
  const params = new URLSearchParams(location.search);       // e.g. /?autostart&view=teach
  if (params.get("view")) showView(params.get("view"));
  if (params.has("autostart")) startCamera();
}

function bindUi() {
  document.querySelectorAll(".tab").forEach((tab) =>
    tab.addEventListener("click", () => showView(tab.dataset.view)));
  $("camera-btn").addEventListener("click", startCamera);
  $("say-en").addEventListener("click", () => state.history[0] && speak(state.history[0].en, "en"));
  $("say-hi").addEventListener("click", () => state.history[0] && speak(state.history[0].hi, "hi"));
  document.querySelectorAll("#speak-mode button").forEach((b) =>
    b.addEventListener("click", () => setSpeakMode(b.dataset.mode)));
  $("undo-btn").addEventListener("click", undo);
  $("clear-btn").addEventListener("click", clearHistory);
  $("copy-btn").addEventListener("click", copyHistory);
  $("train-btn").addEventListener("click", startTraining);
  $("reset-model-btn").addEventListener("click", resetModel);
  $("theme-toggle").addEventListener("click", () => {
    const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    localStorage.setItem("sanket.theme", next);
  });
  $("board-chip").addEventListener("click", () => showView("board"));
  buildPcbHeaders();
  setInterval(tickBoardIdle, 120);
  pollBoardStatus();
  setInterval(pollBoardStatus, 3000);
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea")) return;
    if (e.key === "Backspace") { e.preventDefault(); undo(); }
    if (e.key === "Escape" && state.recording) cancelRecording();
  });
}

function showView(view) {
  state.view = view;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("is-active", t.dataset.view === view));
  document.querySelectorAll(".view").forEach((v) => v.classList.toggle("is-active", v.id === `view-${view}`));
  $(`slot-${view}`).appendChild($("stage"));          // one camera, shown in the active view
  if (state.cameraOn) video.play();
  if (view === "teach") refreshRecordings();
  sendBoardMode();
}

function sendBoardMode() {
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify({ type: "board", on: state.view === "board" }));
}

// -------------------------------------------------------------------- camera
async function startCamera() {
  $("camera-error").textContent = "";
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" }, audio: false });
    video.srcObject = stream;
    await video.play();
    state.cameraOn = true;
    $("stage-start").hidden = true;
    connect();
    requestAnimationFrame(captureLoop);
  } catch (err) {
    $("camera-error").textContent = err.name === "NotAllowedError"
      ? "Camera permission was denied. Allow it in the browser's address bar and try again."
      : `Could not open the camera (${err.name}).`;
  }
}

function connect() {
  const ws = new WebSocket(`ws://${location.host}/ws/recognize`);
  ws.binaryType = "arraybuffer";
  ws.onmessage = (e) => handleMessage(JSON.parse(e.data));
  ws.onclose = () => { state.inFlight = false; setTimeout(connect, 1000); };
  ws.onopen = () => { state.inFlight = false; sendBoardMode(); };
  state.ws = ws;
}

function captureLoop(now) {
  requestAnimationFrame(captureLoop);
  const ws = state.ws;
  if (!ws || ws.readyState !== WebSocket.OPEN || state.inFlight || !video.videoWidth) return;
  if (now - state.lastSend < 1000 / MAX_FPS) return;
  state.lastSend = now;
  state.inFlight = true;
  const w = CAPTURE_WIDTH, h = Math.round((CAPTURE_WIDTH * video.videoHeight) / video.videoWidth);
  if (captureCanvas.width !== w) { captureCanvas.width = w; captureCanvas.height = h; }
  captureCtx.drawImage(video, 0, 0, w, h);
  captureCanvas.toBlob((blob) => {
    if (blob && ws.readyState === WebSocket.OPEN) blob.arrayBuffer().then((buf) => ws.send(buf));
    else state.inFlight = false;
  }, "image/jpeg", 0.75);
}

// ------------------------------------------------------------ recognition UI
function handleMessage(msg) {
  if (msg.type !== "frame") { state.inFlight = false; return; }
  state.inFlight = false;
  const t = performance.now();
  state.frameTimes.push(t);
  while (state.frameTimes.length && t - state.frameTimes[0] > 1000) state.frameTimes.shift();
  $("fps-text").textContent = `Live · ${state.frameTimes.length} fps`;

  drawSkeletons(msg.hands);
  updateDetect(msg);
  updateCards(msg);
  if (msg.committed) commit(msg.committed);
  if (msg.recording) updateRecording(msg.recording);
  if (msg.board) renderBoard(msg);
  if ((msg.source === "board") !== state.board.live) pollBoardStatus();   // board plugged in / out
}

function drawSkeletons(hands) {
  const w = video.videoWidth, h = video.videoHeight;
  if (overlay.width !== w || overlay.height !== h) { overlay.width = w; overlay.height = h; }
  overlayCtx.clearRect(0, 0, w, h);
  const css = getComputedStyle(document.documentElement);
  const colours = [css.getPropertyValue("--accent").trim() || "#d9622b", css.getPropertyValue("--teal").trim() || "#1f6f68"];
  (hands || []).forEach((hand, n) => {
    const pts = hand.points.map(([x, y]) => [x * w, y * h]);
    const unit = Math.max(2.5, w / 260);
    overlayCtx.lineCap = "round";
    overlayCtx.shadowColor = "rgba(0,0,0,.35)";
    overlayCtx.shadowBlur = unit * 2;
    overlayCtx.strokeStyle = "rgba(255,255,255,.92)";
    overlayCtx.lineWidth = unit * 1.6;
    overlayCtx.beginPath();
    for (const [a, b] of HAND_BONES) { overlayCtx.moveTo(...pts[a]); overlayCtx.lineTo(...pts[b]); }
    overlayCtx.stroke();
    overlayCtx.shadowBlur = 0;
    pts.forEach(([x, y], i) => {
      const tip = FINGERTIPS.includes(i);
      overlayCtx.beginPath();
      overlayCtx.arc(x, y, unit * (tip ? 2.4 : 1.5), 0, Math.PI * 2);
      overlayCtx.fillStyle = tip ? colours[n % 2] : "#fff";
      overlayCtx.fill();
    });
  });
}

function updateDetect(msg) {
  const detect = $("detect"), ring = $("hold-ring");
  let label, sub, isSign = false;
  if (!msg.hands || !msg.hands.length) {
    label = "Looking for a hand…"; sub = "Hold your hand up in view";
  } else if (!msg.prediction) {
    label = "Hand found"; sub = "No model loaded";
  } else if (msg.prediction.id === state.noneId) {
    label = "Hand found"; sub = `Not one of the ${state.signs.length} signs`;
  } else {
    const s = state.byId[msg.prediction.id];
    label = s.en; isSign = true;
    sub = `${s.hi} · ${Math.round(msg.prediction.confidence * 100)}%${s.hands === 2 ? " · both hands" : ""}`;
  }
  $("detect-label").textContent = label;
  $("detect-sub").textContent = sub;
  detect.classList.toggle("is-sign", isSign);
  ring.style.strokeDashoffset = RING_LENGTH * (1 - (isSign ? msg.hold : 0));
}

function updateCards(msg) {
  const id = msg.prediction && msg.hold > 0 ? msg.prediction.id : null;
  document.querySelectorAll(".sign-card").forEach((card) => {
    const live = card.dataset.id === id;
    card.classList.toggle("is-live", live);
    card.querySelector(".sign-meter").style.width = live ? `${msg.hold * 100}%` : "0";
  });
}

function commit(phrase) {
  if (state.recording) return;                       // recording is not conversation
  state.history.unshift({ ...phrase, time: new Date() });
  renderCurrent(true);
  renderHistory();
  const card = document.querySelector(`.sign-card[data-id="${phrase.id}"]`);
  if (card) { card.classList.remove("is-hit"); void card.offsetWidth; card.classList.add("is-hit"); }
  const detect = $("detect");
  detect.classList.remove("is-committed"); void detect.offsetWidth; detect.classList.add("is-committed");
  if (state.speakMode === "en") speak(phrase.en, "en");
  if (state.speakMode === "hi") speak(phrase.hi, "hi");
}

function renderCurrent(fresh) {
  const cur = state.history[0];
  $("current-en").textContent = cur ? cur.en : "Show a sign to begin";
  $("current-hi").textContent = cur ? cur.hi : "कोई संकेत दिखाइए";
  $("current-tr").textContent = cur ? cur.translit : "Koi sanket dikhaiye";
  const box = $("current");
  box.classList.remove("is-fresh");
  if (fresh) { void box.offsetWidth; box.classList.add("is-fresh"); }
}

function renderHistory() {
  const list = $("history");
  list.innerHTML = "";
  if (!state.history.length) {
    list.innerHTML = '<li class="history-empty">Recognised phrases appear here, in English and हिंदी.</li>';
    return;
  }
  for (const item of state.history) {
    const li = document.createElement("li");
    li.innerHTML = `<span class="h-en"></span><span class="h-time"></span><span class="h-hi" lang="hi"></span>`;
    li.querySelector(".h-en").textContent = item.en;
    li.querySelector(".h-hi").textContent = item.hi;
    li.querySelector(".h-time").textContent = item.time.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    list.appendChild(li);
  }
}

function undo() { state.history.shift(); renderCurrent(false); renderHistory(); }
function clearHistory() {
  state.history = []; renderCurrent(false); renderHistory();
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify({ type: "reset" }));
}
async function copyHistory() {
  const text = [...state.history].reverse().map((h) => `${h.en} — ${h.hi}`).join("\n");
  try { await navigator.clipboard.writeText(text); flashButton($("copy-btn"), "Copied"); } catch { /* ignore */ }
}
function flashButton(btn, text) {
  const old = btn.textContent; btn.textContent = text; setTimeout(() => (btn.textContent = old), 1200);
}

// --------------------------------------------------------------------- speech
function setSpeakMode(mode) {
  state.speakMode = mode;
  localStorage.setItem("sanket.speak", mode);
  document.querySelectorAll("#speak-mode button").forEach((b) => b.classList.toggle("is-on", b.dataset.mode === mode));
}

function speak(text, lang) {
  if (!("speechSynthesis" in window) || !text) return;
  const utterance = new SpeechSynthesisUtterance(text);
  const voices = speechSynthesis.getVoices();
  const prefix = lang === "hi" ? "hi" : "en";
  utterance.voice = voices.find((v) => v.lang.toLowerCase().startsWith(lang === "hi" ? "hi" : "en-in"))
                 || voices.find((v) => v.lang.toLowerCase().startsWith(prefix)) || null;
  utterance.lang = lang === "hi" ? "hi-IN" : "en-IN";
  utterance.rate = 0.95;
  speechSynthesis.cancel();
  speechSynthesis.speak(utterance);
}

// ---------------------------------------------------------------- sign cards
function poseSvg(pose, { size = null, compact = false } = {}) {
  // Filled hand silhouette(s): thick rounded strokes + palm, fine skeleton, fingertip dots.
  // `pose` is 21 points (one hand) or {hands: [21 points, 21 points]} (two-hand sign).
  const NS = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(NS, "svg");
  svg.classList.add("sign-art");
  if (!pose) return svg;
  const hands = pose.hands ? pose.hands : [pose];
  // Two-hand signs: add forearms (wrist -> away from the fingers) so the arms of
  // namaste, the heart, the T and the X are visible, not just floating hands.
  const handSize = (h) => Math.max(...h.map((p) => Math.hypot(p[0] - h[0][0], p[1] - h[0][1])));
  const forearms = hands.length > 1 ? hands.map((h) => {
    const [wx, wy] = h[0], [mx, my] = h[9];
    const d = Math.hypot(mx - wx, my - wy) || 1, len = handSize(h) * 1.25;
    return [[wx, wy], [wx - ((mx - wx) / d) * len, wy - ((my - wy) / d) * len]];
  }) : [];
  const all = [...hands.flat(), ...forearms.flat()];
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const pad = hands.length > 1 ? 0.12 : 0.2;
  const minX = Math.min(...xs) - pad, maxX = Math.max(...xs) + pad;
  const minY = Math.min(...ys) - pad, maxY = Math.max(...ys) + pad;
  const side = Math.max(maxX - minX, maxY - minY);
  const cx = (minX + maxX) / 2, cy = (minY + maxY) / 2;
  svg.setAttribute("viewBox", `${cx - side / 2} ${cy - side / 2} ${side} ${side}`);
  if (size) { svg.setAttribute("width", size); svg.setAttribute("height", size); }

  const el = (tag, attrs) => {
    const node = document.createElementNS(NS, tag);
    for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
    svg.appendChild(node);
    return node;
  };
  forearms.forEach(([[ax, ay], [bx, by]], i) => {
    const k = handSize(hands[i]) || 1;
    el("path", { d: `M${ax},${ay}L${bx},${by}`, class: "hand-fill forearm", "stroke-width": 0.3 * k });
  });
  // stroke width relative to one hand's size so two-hand drawings look the same weight
  for (const hand of hands) {
    const k = handSize(hand) || 1;
    const bones = HAND_BONES.map(([a, b]) => `M${hand[a][0]},${hand[a][1]}L${hand[b][0]},${hand[b][1]}`).join("");
    const width = (compact ? 0.2 : 0.17) * k;
    el("polygon", { points: PALM.map((i) => hand[i].join(",")).join(" "), class: "hand-fill", "stroke-width": width });
    el("path", { d: bones, class: "hand-fill", "stroke-width": width });
    if (!compact) el("path", { d: bones, class: "bone", "stroke-width": 0.022 * k });
    FINGERTIPS.forEach((i) => el("circle", { cx: hand[i][0], cy: hand[i][1], r: (compact ? 0.07 : 0.055) * k, class: "tip" }));
  }
  return svg;
}

function renderSignGrid() {
  const grid = $("sign-grid");
  grid.innerHTML = "";
  state.signs.forEach((s, i) => {
    const card = document.createElement("article");
    card.className = "sign-card";
    card.dataset.id = s.id;
    card.innerHTML = `<span class="sign-num">${String(i + 1).padStart(2, "0")}</span>` +
      (s.hands === 2 ? '<span class="two-hand-badge">2 hands</span>' : "");
    card.appendChild(poseSvg(s.pose));
    card.insertAdjacentHTML("beforeend",
      `<h3 class="sign-en"></h3><p class="sign-hi" lang="hi"></p><p class="sign-hint"></p><span class="sign-meter"></span>`);
    card.querySelector(".sign-en").textContent = s.en;
    card.querySelector(".sign-hi").textContent = `${s.hi} · ${s.translit}`;
    card.querySelector(".sign-hint").textContent = s.hint;
    grid.appendChild(card);
  });
}

// --------------------------------------------------------------------- teach
function teachEntries() {
  return [{ id: state.noneId, en: NONE_LABEL.en, hi: NONE_LABEL.hi, pose: null, hands: 1 }, ...state.signs];
}

function renderTeachList() {
  const list = $("teach-list");
  list.innerHTML = "";
  for (const s of teachEntries()) {
    const row = document.createElement("div");
    row.className = "teach-row";
    row.dataset.id = s.id;
    const art = poseSvg(s.pose, { compact: true });
    if (!s.pose) {
      art.setAttribute("viewBox", "-1 -1 2 2");
      art.innerHTML = '<circle r=".5" fill="none" stroke="currentColor" stroke-width=".08" stroke-dasharray=".15 .12" opacity=".5"/>';
    }
    row.appendChild(art);
    row.insertAdjacentHTML("beforeend", `
      <div><div class="teach-name"><span class="t-en"></span><small lang="hi" class="t-hi"></small></div>
           <div class="teach-bar"><span></span></div></div>
      <div class="teach-actions"><button class="rec-btn">Record</button><button class="del-btn" title="Delete recordings">×</button></div>`);
    row.querySelector(".t-en").textContent = s.en + (s.hands === 2 ? "  ·  2 hands" : "");
    row.querySelector(".t-hi").textContent = s.hi;
    row.querySelector(".rec-btn").addEventListener("click", () => recordSign(s.id));
    row.querySelector(".del-btn").addEventListener("click", () => deleteRecordings(s.id));
    list.appendChild(row);
  }
}

async function refreshRecordings() {
  const data = await (await fetch("/api/recordings")).json();
  let total = 0;
  document.querySelectorAll(".teach-row").forEach((row) => {
    const n = data.counts[row.dataset.id] || 0;
    total += n;
    const bar = row.querySelector(".teach-bar");
    bar.querySelector("span").style.width = `${Math.min(100, (n / data.target) * 100)}%`;
    bar.classList.toggle("is-full", n >= data.target);
    row.querySelector(".rec-btn").textContent = n ? `Record more (${n})` : "Record";
  });
  $("train-btn").disabled = total === 0 || state.recording !== null;
}

async function deleteRecordings(id) {
  if (!confirm("Delete your recordings of this sign?")) return;
  await fetch(`/api/recordings/${id}`, { method: "DELETE" });
  refreshRecordings();
}

async function recordSign(id) {
  if (!state.cameraOn) { await startCamera(); if (!state.cameraOn) return; }
  if (state.recording) return;
  state.recording = { id };
  document.querySelectorAll(".rec-btn").forEach((b) => (b.disabled = true));
  $("train-btn").disabled = true;
  const name = id === state.noneId ? NONE_LABEL.en : state.byId[id].en;

  const countdown = $("countdown");
  countdown.hidden = false;
  for (const n of [3, 2, 1]) {
    countdown.innerHTML = `<span>${n}</span>`;
    await new Promise((r) => setTimeout(r, 800));
  }
  countdown.hidden = true;
  $("record-hud").hidden = false;
  $("record-label").textContent = `Recording “${name}” · Esc to stop`;
  $("record-bar").style.width = "0";
  state.ws.send(JSON.stringify({ type: "record", sign: id, count: 60 }));
}

function cancelRecording() {
  if (state.ws?.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify({ type: "cancel_record" }));
  state.recording = null;
  $("record-hud").hidden = true;
  $("countdown").hidden = true;
  document.querySelectorAll(".rec-btn").forEach((b) => (b.disabled = false));
  refreshRecordings();
}

function updateRecording(rec) {
  $("record-bar").style.width = `${(rec.count / rec.target) * 100}%`;
  if (rec.hands_needed === 2 && rec.count === 0) $("record-label").textContent = "Show both hands…";
  if (rec.done) {
    $("record-label").textContent = "Saved ✓";
    setTimeout(() => ($("record-hud").hidden = true), 900);
    state.recording = null;
    document.querySelectorAll(".rec-btn").forEach((b) => (b.disabled = false));
    refreshRecordings();
  }
}

async function startTraining() {
  const res = await fetch("/api/train", { method: "POST" });
  if (!res.ok) { $("train-result").textContent = (await res.json()).detail; return; }
  $("train-btn").disabled = true;
  $("train-progress").hidden = false;
  $("train-result").textContent = "";
  pollTraining();
}

async function pollTraining() {
  const s = await (await fetch("/api/train/status")).json();
  if (s.running) {
    const pct = s.epochs ? (s.epoch / s.epochs) * 100 : 3;
    $("train-bar").style.width = `${Math.max(3, pct)}%`;
    $("train-status").textContent = s.epochs ? `Training the ${s.stage} model… epoch ${s.epoch} of ${s.epochs}` : "Loading data…";
    setTimeout(pollTraining, 700);
    return;
  }
  $("train-bar").style.width = "100%";
  $("train-progress").hidden = true;
  $("train-btn").disabled = false;
  if (s.error) { $("train-result").textContent = s.error; return; }
  const r = s.result || {};
  const pct = (v) => (v !== undefined ? `${(parseFloat(v) * 100).toFixed(1)}%` : "–");
  const yours = [r.one_user_test, r.two_user_test].filter(Boolean).map(pct).join(" / ");
  $("train-result").textContent =
    `Done. Your held-out signs: ${yours || "–"} · unseen people: ${pct(r.one_hagrid_test)}. The new model is live.`;
  updateModelChip(s.model);
}

async function resetModel() {
  if (!confirm("Go back to the original model? Your recordings are kept.")) return;
  updateModelChip(await (await fetch("/api/model/reset", { method: "POST" })).json());
  $("train-result").textContent = "Using the original model.";
}

function updateModelChip(model) {
  state.modelInfo = model;
  renderMemory(model);
  const chip = $("model-chip");
  chip.classList.toggle("is-ready", !!model.loaded);
  chip.classList.toggle("is-personal", !!model.personalized);
  if (!model.loaded) { $("model-chip-text").textContent = "No model trained"; return; }
  const acc = (v) => (v ? `${(v * 100).toFixed(1)}%` : "");
  $("model-chip-text").textContent = model.personalized
    ? `Personalised · your signs ${acc(model.user_test_accuracy)}`
    : `Sign model · ${acc(model.hagrid_test_accuracy)} on unseen people`;
}

// ============================================================ on the board
// Renders the per-frame telemetry from the server. "Real" numbers come from the
// exact int8 models the STM32 runs. With the NUCLEO board plugged in (gt-web finds
// it), the reply, timing, LEDs and LCD are the board's own; otherwise they are a
// simulation of what the firmware does.

const escapeHtml = (t) => t.replace(/[&<>]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;" })[c]);
const signName = (id) => (id === state.noneId ? "no sign" : state.byId[id]?.en || id);

async function pollBoardStatus() {
  let s;
  try { s = await (await fetch("/api/board")).json(); } catch { return; }
  state.boardStatus = s;
  const live = !!s.connected;
  state.board.live = live;
  const chip = $("board-chip"), status = $("hw-status");
  const warn = live && (!s.models_match || !String(s.lcd).startsWith("LCD ok"));
  chip.classList.toggle("is-live", live && !warn);
  chip.classList.toggle("is-warn", warn);
  $("board-chip-text").textContent = live ? `Board live · ${s.cpu_mhz || 480} MHz` : "Board: simulated";
  let text;
  if (!live) text = s.mode === "off" ? "Board link off (gt-web --board off): simulating."
                                     : "Board not connected: simulating. Plug the NUCLEO in (ST-LINK USB) and it goes live.";
  else {
    text = `Live: NUCLEO-H753ZI on ${s.port} · firmware ${s.firmware} · ${s.lcd}.`;
    if (!s.models_match) text += " The board has different models than this website (after Teach → Train?): run gt-export-landmarks, then make flash.";
  }
  status.textContent = text;
  status.className = `hw-status${live ? (warn ? " is-warn" : " is-live") : ""}`;
  if (state.modelInfo) renderMemory(state.modelInfo);
  document.querySelectorAll(".tag[data-live]").forEach((tag) => {
    if (!tag.dataset.sim) tag.dataset.sim = tag.textContent;
    tag.textContent = live ? tag.dataset.live : tag.dataset.sim;
    tag.classList.toggle("real", live);
    tag.classList.toggle("sim", !live);
  });
}

function buildPcbHeaders() {
  const NS = "http://www.w3.org/2000/svg";
  for (const [id, x] of [["pcb-header-left", 34], ["pcb-header-right", 318]]) {
    const g = $(id);
    for (let i = 0; i < 14; i++) for (let j = 0; j < 2; j++) {
      const r = document.createElementNS(NS, "rect");
      r.setAttribute("x", x + j * 7); r.setAttribute("y", 40 + i * 9.4);
      r.setAttribute("width", 5); r.setAttribute("height", 5); r.setAttribute("rx", 1);
      g.appendChild(r);
    }
  }
}

function setLed(id, on) { $(id).classList.toggle("on", on); }

function setLcd(row, text) {
  const el = $(`lcd-${row}`);
  const padded = (text || "").padEnd(16, " ").slice(0, 16);
  if (el.dataset.text === padded) return;
  el.dataset.text = padded;
  el.innerHTML = [...padded].map((ch) => `<span>${ch === " " ? "&nbsp;" : escapeHtml(ch)}</span>`).join("");
}

// Same layout as the firmware (firmware/app/src/lcd_view.c): row 0 the phrase,
// scrolling after a 1.5 s pause; row 1 the live result or the link state.
const LCD_SCROLL_PAUSE_MS = 1500, LCD_SCROLL_STEP_MS = 300, LCD_LINK_IDLE_MS = 3000;

function lcdRows(v, now) {
  let row0;
  if (!v.phrase) row0 = v.anyFrame ? "Show a sign..." : "Sanket  v2";
  else if (v.phrase.length <= 16) row0 = v.phrase;
  else {
    const loop = `${v.phrase}    `, shown = now - v.phraseSince;
    const offset = shown < LCD_SCROLL_PAUSE_MS ? 0 : Math.floor((shown - LCD_SCROLL_PAUSE_MS) / LCD_SCROLL_STEP_MS) % loop.length;
    row0 = (loop + loop).slice(offset, offset + 16);
  }
  const row1 = !v.anyFrame || now - v.lastFrame > LCD_LINK_IDLE_MS ? "waiting for PC.." : v.live;
  return [row0, row1];
}

function lcdLive(pred, hasHands) {
  if (!hasHands || !pred) return "no hand";
  if (pred.id === state.noneId) return "no sign";
  const name = pred.id.replace(/_/g, " ").slice(0, 11).padEnd(12);
  return `${name}${String(Math.min(100, Math.round(pred.confidence * 100))).padStart(3)}%`;
}

function tickBoardIdle() {
  const b = state.board;
  const now = performance.now();
  if (now < b.commitUntil) setLed("led-green", true);
  else setLed("led-green", Math.floor(now / 500) % 2 === 0);      // heartbeat, like the firmware
  const [r0, r1] = lcdRows(b.lcd, now);
  setLcd(1, r0);
  setLcd(2, r1);
}

function renderBoard(msg) {
  const t = msg.board, b = state.board, now = performance.now();
  setLed("led-yellow", true);
  setTimeout(() => setLed("led-yellow", false), 45);
  setLed("led-red", !state.modelInfo?.loaded);
  if (msg.committed) {
    b.commitUntil = now + 600;
    b.lcd.phrase = msg.committed.en.normalize("NFKD").replace(/[^\x20-\x7d]/g, "?").slice(0, 47);
    b.lcd.phraseSince = now;
  }
  const pred = msg.prediction;
  b.lcd.live = lcdLive(pred, msg.hands && msg.hands.length);
  b.lcd.lastFrame = now;
  b.lcd.anyFrame = true;
  const reply = t.live ? t.link.reply : t.sim?.reply;
  if (reply) {
    b.console.push({ line: reply, commit: !!msg.committed });
    b.console = b.console.slice(-9);
  }
  if (now - b.last < 100) return;                     // the dashboard itself at ~10 fps
  b.last = now;

  // 1. keypoints
  $("pb-hands-sub").textContent = t.hands
    ? `${t.hands} hand${t.hands > 1 ? "s" : ""} found · MediaPipe took ${t.landmark_ms} ms on the laptop`
    : "No hand in view: the board gets an empty frame (its LCD shows \"no hand\").";
  renderFeatureHand(t);
  $("pb-hand-stats").innerHTML = t.model ? `
    <dt>Model</dt><dd>${t.model} (${t.layers[0]} inputs)</dd>
    <dt>Prediction</dt><dd>${escapeHtml(signName(pred.id))}</dd>
    <dt>Same net on laptop</dt><dd>${t.classify_us} µs (NumPy, float)</dd>
    <dt>Frame</dt><dd>#${t.sequence}</dd>` : `<dt>Frame</dt><dd>#${t.sequence}</dd>`;

  // 2. features + int8
  drawFeatureBars(t.features || []);
  if (t.quant?.scale) {
    const zp = t.quant.zero_point;
    $("pb-quant-sub").textContent = `Wrist at the origin, scaled to [-1, 1]. int8: q = round(x / ${t.quant.scale.toFixed(5)}) ${zp >= 0 ? "+" : "−"} ${Math.abs(zp)}`;
  }
  $("pb-int8").innerHTML = (t.int8 || []).map((v) => `<span>${v}</span>`).join("");

  // 3. packet
  if (t.packet_hex) {
    const bytes = t.packet_hex.match(/../g);
    const cls = (i) => (i < 4 ? "m" : i < 14 ? "h" : i >= bytes.length - 2 ? "c" : "p");
    $("pb-packet").innerHTML = bytes.map((x, i) => `<b class="${cls(i)}">${x}</b>`).join(" ");
    const n = bytes.length, uart = t.live ? t.link.uart_ms : t.sim?.uart_ms;
    const what = n <= 16 ? "no hand: an empty frame" : n > 300 ? "two hands: 42 + 87 float32 features" : "one hand: 42 float32 features";
    $("pb-packet-sub").textContent = `${n} bytes (${what}) ${t.live ? "sent to the board" : "for the board"} ` +
      `≈ ${uart} ms at 921600 baud with the reply. An image frame would be 19,218 bytes.`;
  } else {
    $("pb-packet").textContent = "—";
  }

  // 4. network
  drawNetwork(t);
  $("pb-outputs").innerHTML = (t.outputs || []).map((o) => `
    <div class="out-row"><span>${escapeHtml(signName(o.id))}</span>
      <div class="bar"><span style="width:${(o.p * 100).toFixed(1)}%"></span></div>
      <span class="pct">${(o.p * 100).toFixed(1)}%</span></div>`).join("");
  if (t.layers) {
    $("pb-net-sub").textContent = `${t.layers.join(" → ")} neurons · ${t.macs.toLocaleString()} multiply-accumulates per frame.`;
  }
  if (t.live) {
    const us = t.link.inference_us;
    $("pb-sim").innerHTML = `
      <div><b>${us} µs</b><span>int8 inference on the M7 (measured)</span></div>
      <div><b>${t.link.round_trip_ms} ms</b><span>USB round trip, laptop → board → laptop</span></div>
      <div><b>${t.int8_bytes ? (t.int8_bytes / 1024).toFixed(1) + " KB" : "—"}</b><span>int8 model in flash</span></div>
      <div><b>${(100 * (us / 1000) / 50).toFixed(2)}%</b><span>CPU load at 20 fps</span></div>`;
  } else if (t.sim && t.layers) {
    $("pb-sim").innerHTML = `
      <div><b>~${Math.round(t.sim.inference_us)} µs</b><span>inference on the M7 (est.)</span></div>
      <div><b>${(t.sim.cycles / 1000).toFixed(0)}k</b><span>CPU cycles @ ${t.sim.clock_mhz} MHz</span></div>
      <div><b>${(t.int8_bytes / 1024).toFixed(1)} KB</b><span>int8 model in flash (real)</span></div>
      <div><b>${(100 * (t.sim.inference_us / 1000) / 50).toFixed(1)}%</b><span>CPU load at 20 fps (est.)</span></div>`;
  }

  // 5. vote window
  const win = t.window || [];
  const cells = Array.from({ length: t.window_size }, (_, i) => win[i - (t.window_size - win.length)]);
  $("pb-window").innerHTML = cells.map((id) => {
    if (id === undefined) return `<div class="vote none">·</div>`;
    const cls = id === null ? "none" : pred && id === pred.id && id !== state.noneId ? "match" : "";
    return `<div class="vote ${cls}" title="${id ?? "unsure"}">${id === null ? "unsure" : escapeHtml(id === state.noneId ? "none" : id.replace(/_/g, " "))}</div>`;
  }).join("");
  $("pb-window-sub").textContent = `A phrase is committed when ${t.min_votes} of the last ${t.window_size} frames agree (oldest → newest).`;

  // 6. console
  $("pb-console").innerHTML = b.console.map((c) => `<span class="${c.commit ? "commit" : ""}">${escapeHtml(c.line)}</span>`).join("\n");
}

function renderFeatureHand(t) {
  const svg = $("pb-hand-art");
  svg.innerHTML = "";
  if (!t.features) return;
  const f = t.features;
  const hand = (o) => Array.from({ length: 21 }, (_, i) => [f[o + 2 * i], f[o + 2 * i + 1]]);
  const hands = [hand(0)];
  if (f.length > 42) {                                     // place the second hand like the model sees it
    const ratio = Math.exp(f[86]), dx = f[84], dy = f[85];
    hands.push(hand(42).map(([x, y]) => [dx + x * ratio, dy + y * ratio]));
  }
  const all = hands.flat(), pad = 0.15;
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const side = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys)) + 2 * pad;
  const cx = (Math.max(...xs) + Math.min(...xs)) / 2, cy = (Math.max(...ys) + Math.min(...ys)) / 2;
  svg.setAttribute("viewBox", `${cx - side / 2} ${cy - side / 2} ${side} ${side}`);
  const k = side / 2.4;
  hands.forEach((h, n) => {
    const d = HAND_BONES.map(([a, b]) => `M${h[a][0]},${h[a][1]}L${h[b][0]},${h[b][1]}`).join("");
    svg.insertAdjacentHTML("beforeend",
      `<path d="${d}" class="bone ${n ? "second" : ""}" stroke-width="${0.05 * k}"/>` +
      h.map(([x, y]) => `<circle cx="${x}" cy="${y}" r="${0.035 * k}"/>`).join(""));
  });
}

function drawFeatureBars(features) {
  const c = $("pb-features"), ctx = c.getContext("2d");
  const W = c.width = c.clientWidth * devicePixelRatio, H = c.height = c.clientHeight * devicePixelRatio;
  ctx.clearRect(0, 0, W, H);
  if (!features.length) return;
  const css = getComputedStyle(document.documentElement);
  const pos = css.getPropertyValue("--teal").trim(), neg = css.getPropertyValue("--accent").trim();
  const bw = W / features.length;
  ctx.fillStyle = css.getPropertyValue("--line").trim();
  ctx.fillRect(0, H / 2, W, 1);
  features.forEach((v, i) => {
    const h = Math.max(-1, Math.min(1, v)) * (H / 2 - 4);
    ctx.fillStyle = v >= 0 ? pos : neg;
    ctx.fillRect(i * bw + bw * 0.15, H / 2 - Math.max(h, 0), bw * 0.7, Math.abs(h));
  });
}

function drawNetwork(t) {
  const c = $("pb-net"), ctx = c.getContext("2d");
  const W = c.width = c.clientWidth * devicePixelRatio, H = c.height = c.clientHeight * devicePixelRatio;
  ctx.clearRect(0, 0, W, H);
  if (!t.layers) return;
  const css = getComputedStyle(document.documentElement);
  const ink = css.getPropertyValue("--muted").trim(), accent = css.getPropertyValue("--accent").trim();
  const teal = css.getPropertyValue("--teal").trim();
  const probs = new Array(t.layers[t.layers.length - 1]).fill(0);
  // outputs only has the top 6: enough for the brightest cells
  const columns = [t.features.map(Math.abs), ...t.activations, probs];
  (t.outputs || []).forEach((o, i) => { probs[i] = o.p; });
  const labelH = 18 * devicePixelRatio, top = 8 * devicePixelRatio, colH = H - labelH - top;
  const n = columns.length, gap = W / n, colW = Math.min(46 * devicePixelRatio, gap * 0.42);
  const xOf = (i) => gap * i + gap / 2 - colW / 2;

  ctx.globalAlpha = 0.12; ctx.strokeStyle = ink; ctx.lineWidth = devicePixelRatio;     // connections
  for (let i = 0; i < n - 1; i++) for (let k = 0; k < 14; k++) {
    ctx.beginPath();
    ctx.moveTo(xOf(i) + colW, top + ((k * 37) % 100) / 100 * colH);
    ctx.lineTo(xOf(i + 1), top + ((k * 61 + 13) % 100) / 100 * colH);
    ctx.stroke();
  }
  ctx.globalAlpha = 1;
  columns.forEach((vals, i) => {
    const max = Math.max(1e-6, ...vals), cellH = colH / vals.length;
    vals.forEach((v, j) => {
      const a = Math.min(1, v / max);
      ctx.fillStyle = i === n - 1 ? accent : teal;
      ctx.globalAlpha = 0.08 + 0.92 * a;
      ctx.fillRect(xOf(i), top + j * cellH, colW, Math.max(cellH - (vals.length < 40 ? devicePixelRatio : 0), devicePixelRatio * 0.6));
    });
    ctx.globalAlpha = 1;
    ctx.fillStyle = ink;
    ctx.font = `${11 * devicePixelRatio}px -apple-system, sans-serif`;
    ctx.textAlign = "center";
    const name = i === 0 ? "input" : i === n - 1 ? "output" : `hidden ${i}`;
    ctx.fillText(`${name} · ${t.layers[i]}`, xOf(i) + colW / 2, H - 4 * devicePixelRatio);
  });
}

function renderMemory(model) {
  if (!model?.loaded) return;
  // Sizes from the firmware build (arm-none-eabi-size, firmware 2.0.0) and the model files.
  const kb = (b) => (b || 0) / 1024;
  const oneKb = kb(model.one_hand?.int8_bytes), twoKb = kb(model.two_hand?.int8_bytes);
  const flashKb = 2048, buildKb = 362;              // whole firmware image incl. both models
  const firmwareKb = buildKb - oneKb - twoKb;
  const seg = (v, total, colour) => `<i style="width:${(v / total) * 100}%;background:${colour}"></i>`;
  const arenas = state.boardStatus?.arena_bytes || [5760, 5632];
  const arenaKb = kb(arenas[0] + arenas[1]);
  $("pb-memory").innerHTML = `
    <div class="mem-row"><div class="mem-head"><span>Flash</span><span>${buildKb} KB of 2 MB</span></div>
      <div class="mem-bar">${seg(firmwareKb, flashKb, "#8a63d2")}${seg(oneKb, flashKb, "var(--accent)")}${seg(twoKb, flashKb, "var(--teal)")}</div>
      <div class="mem-legend"><span><i style="background:#8a63d2"></i>firmware, TFLite Micro, CMSIS-NN ${firmwareKb.toFixed(0)} KB</span>
        <span><i style="background:var(--accent)"></i>one-hand model ${oneKb.toFixed(1)} KB</span>
        <span><i style="background:var(--teal)"></i>two-hand model ${twoKb.toFixed(1)} KB</span>
        <span>${(flashKb - buildKb).toFixed(0)} KB free</span></div></div>
    <div class="mem-row"><div class="mem-head"><span>RAM used by the hand-sign models</span><span>${arenaKb.toFixed(1)} KB of 1 MB</span></div>
      <div class="mem-bar">${seg(kb(arenas[0]), 1024, "var(--accent)")}${seg(kb(arenas[1]), 1024, "var(--teal)")}</div>
      <div class="mem-legend"><span><i style="background:var(--accent)"></i>one-hand arena ${kb(arenas[0]).toFixed(1)} KB</span>
        <span><i style="background:var(--teal)"></i>two-hand arena ${kb(arenas[1]).toFixed(1)} KB</span>
        <span>${state.boardStatus?.connected ? "reported by the board" : "measured with the same code on the PC"}</span>
        <span>the old 96×96 image CNN needs ≈ 384 KB</span></div></div>`;
}
