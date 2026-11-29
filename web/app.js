// Paradigm Sprite Forge - app window logic (plain JavaScript, no libraries)
"use strict";

const $ = (s) => document.querySelector(s);
const $$ = (s) => [...document.querySelectorAll(s)];
let STATUS = null;
let LIB = [];
let view = "character";

const VIEW_INFO = {
  character: { title: "Characters", kinds: ["character"], hint: "Describe a hero, enemy or villager. They're drawn at a slight angle facing right, ready to animate.",
    placeholder: "e.g. a young knight with a red scarf and a wooden shield" },
  item: { title: "Items & icons", kinds: ["item"], hint: "Weapons, potions, coins, keys, food… anything for an inventory or a pickup.",
    placeholder: "e.g. a glowing blue health potion in a round bottle" },
  prop: { title: "Props & UI", kinds: ["prop", "ui"], hint: "Objects for your levels (chests, trees, signs) or interface pieces (buttons, frames, hearts).",
    placeholder: "e.g. a wooden treasure chest with gold trim" },
  background: { title: "Backgrounds", kinds: ["background"], hint: "Wide scenery that repeats seamlessly from side to side, for scrolling levels.",
    placeholder: "e.g. misty pine forest at dusk with distant mountains" },
};
const KIND_LABEL = { character: "Character", item: "Item", prop: "Prop", ui: "UI", background: "Background", tileset: "Tileset", texture: "Texture" };

// ---------------------------------------------------------------------------
// helpers
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.error) throw new Error(j.error || `Error ${r.status}`);
  return j;
}
function toast(msg, bad = false) {
  const t = $("#toast");
  t.textContent = msg; t.className = "toast" + (bad ? " bad" : ""); t.hidden = false;
  clearTimeout(toast._t); toast._t = setTimeout(() => (t.hidden = true), bad ? 7000 : 3500);
}
function chips(el, items, active, onPick) {
  el.innerHTML = "";
  for (const [key, label] of items) {
    const b = document.createElement("button");
    b.textContent = label; b.dataset.key = key;
    if (key === active) b.classList.add("active");
    b.onclick = () => { $$(`#${el.id} button`).forEach((x) => x.classList.toggle("active", x === b)); onPick(key); };
    el.appendChild(b);
  }
}
const cacheBust = () => `?t=${Date.now()}`;
const loadImg = (src) => new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = rej; i.src = src; });

async function runJob(jobId, box) {
  box.hidden = false; box.classList.remove("failed");
  const bar = box.querySelector("i"), txt = box.querySelector("span");
  const t0 = Date.now();
  while (true) {
    const j = await api(`/api/jobs/${jobId}`);
    bar.style.width = `${Math.round(j.progress * 100)}%`;
    const secs = Math.round((Date.now() - t0) / 1000);
    txt.textContent = `${j.message} (${secs}s)`;
    if (j.status === "done") { box.hidden = true; return j.result; }
    if (j.status === "failed") { box.classList.add("failed"); txt.textContent = j.error; throw new Error(j.error); }
    await new Promise((r) => setTimeout(r, 700));
  }
}

// ---------------------------------------------------------------------------
// status / engine badge
async function refreshStatus() {
  STATUS = await api("/api/status");
  const b = $("#engine-badge");
  if (STATUS.engine === "ai") {
    b.textContent = `AI ready${STATUS.gpu.ok ? " · " + STATUS.gpu.name.replace("NVIDIA GeForce ", "") : ""}`;
    b.className = "badge ok";
  } else {
    b.textContent = STATUS.models.running ? `Downloading AI… ${STATUS.models.downloaded_gb} / ${STATUS.models.total_gb} GB` : "Demo mode: AI not set up yet (click)";
    b.className = "badge demo";
  }
  renderAiState();
}
$("#engine-badge").onclick = () => showView("settings");

function renderAiState() {
  if (!STATUS) return;
  const el = $("#ai-state"), m = STATUS.models, g = STATUS.gpu;
  const gpuLine = g.ok ? `✅ Graphics card: <b>${g.name}</b> (${g.vram_gb} GB)` : `⚠️ ${g.reason}`;
  let modelLine;
  if (STATUS.engine === "ai") modelLine = "✅ The AI is installed and ready. Pictures are made on your own PC.";
  else if (m.done) modelLine = "✅ AI downloaded. " + (g.ok ? "Restart the app to start using it." : "It needs an NVIDIA graphics card to run.");
  else modelLine = `The AI isn't downloaded yet. Until then the app runs in <b>demo mode</b> with simple placeholder pictures, so you can try every button.<br>Free disk space: ${m.free_disk_gb} GB (needs about ${m.total_gb} GB).`;
  el.innerHTML = `<p>${gpuLine}</p><p>${modelLine}</p>` + (m.error ? `<p class="hint" style="color:var(--bad)">Download problem: ${m.error}. Check your internet connection and press the button to carry on where it stopped.</p>` : "");
  $("#dl-go").hidden = m.done || m.running;
  const job = $("#dl-job");
  job.hidden = !m.running;
  if (m.running) {
    job.querySelector("i").style.width = `${Math.min(100, (m.downloaded_gb / m.total_gb) * 100)}%`;
    job.querySelector("span").textContent = `${m.current || "Downloading"}… ${m.downloaded_gb} of ~${m.total_gb} GB`;
  }
  $("#lib-path").textContent = STATUS.library;
}
$("#dl-go").onclick = async () => { await api("/api/setup/download", {}); refreshStatus(); };
setInterval(() => { if (STATUS && (STATUS.models.running || view === "settings")) refreshStatus(); }, 3000);
setInterval(() => fetch("/api/ping").catch(() => {}), 15000);

// ---------------------------------------------------------------------------
// navigation
function showView(v) {
  view = v;
  $$("#nav button").forEach((b) => b.classList.toggle("active", b.dataset.view === v));
  const make = VIEW_INFO[v];
  $("#view-make").hidden = !make;
  $("#view-tileset").hidden = v !== "tileset";
  $("#view-library").hidden = v !== "library";
  $("#view-settings").hidden = v !== "settings";
  if (make) setupMake(v);
  if (v === "library") renderLibrary();
  if (v === "tileset") renderRecent();
  if (v === "settings") { refreshStatus(); fillSettings(); }
}
$$("#nav button").forEach((b) => (b.onclick = () => showView(b.dataset.view)));

// ---------------------------------------------------------------------------
// make form
let makeKind = "character", makeStyle = "pixel", refData = null;
const SIZES = { character: [32, 48, 64, 96, 128], item: [16, 24, 32, 48, 64], prop: [32, 48, 64, 96, 128], ui: [16, 32, 48, 64, 96, 128], background: [256, 320, 384, 480, 640] };

function setupMake(v) {
  const info = VIEW_INFO[v];
  $("#make-title").textContent = info.title;
  $("#make-hint").textContent = info.hint;
  $("#desc").placeholder = info.placeholder;
  $("#subkind-row").hidden = info.kinds.length < 2;
  chips($("#subkind"), info.kinds.map((k) => [k, STATUS.kinds[k].label]), info.kinds[0], (k) => { makeKind = k; applyKindDefaults(); });
  makeKind = info.kinds[0];
  applyKindDefaults();
  renderRecent();
}
function applyKindDefaults() {
  const k = STATUS.kinds[makeKind];
  const sel = $("#size");
  sel.innerHTML = SIZES[makeKind].map((s) => `<option value="${s}" ${s === k.size ? "selected" : ""}>${makeKind === "background" ? `${s} × ${Math.round(s * 9 / 16)}` : `${s} × ${s}`}</option>`).join("");
  $("#colors").value = k.colors; $("#colors-out").textContent = k.colors;
  applyStyle();
}
// Painted styles keep full colour (no colour count) and draw their own edges,
// so the colour slider and outline are hidden and big sizes are the default.
const isPainted = (s) => (STATUS.painted_styles || []).includes(s);
function applyStyle() {
  const p = isPainted(makeStyle);
  $("#colors").parentElement.hidden = p;
  $("#outline").checked = !p && ["character", "item", "prop"].includes(makeKind);
  $("#outline").parentElement.hidden = p || makeKind === "background";
  if (p && ["character", "prop"].includes(makeKind)) $("#size").value = "128";
}
function applyTileStyle() { $("#t-colors").parentElement.hidden = isPainted(tStyle); }
$("#colors").oninput = () => ($("#colors-out").textContent = $("#colors").value);
$("#t-colors").oninput = () => ($("#t-colors-out").textContent = $("#t-colors").value);
$("#ref").onchange = () => {
  const f = $("#ref").files[0];
  if (!f) { refData = null; $("#ref-preview").hidden = true; return; }
  const rd = new FileReader();
  rd.onload = () => { refData = rd.result; $("#ref-preview").src = refData; $("#ref-preview").hidden = false; };
  rd.readAsDataURL(f);
};

$("#go").onclick = async () => {
  const desc = $("#desc").value.trim();
  if (!desc) { toast("Type a description first, for example “a goblin archer in green leather”.", true); $("#desc").focus(); return; }
  $("#go").disabled = true;
  try {
    const { job } = await api("/api/create", {
      kind: makeKind, desc, style: makeStyle, size: +$("#size").value, colors: +$("#colors").value,
      count: +$("#count").value, outline: $("#outline").checked, reference: refData,
      seed: $("#seed").value ? +$("#seed").value : null,
    });
    const grid = $("#recent");
    if (grid) { grid.querySelector(".empty")?.remove(); for (let i = 0; i < +$("#count").value; i++) { const ph = document.createElement("div"); ph.className = "tile placeholder"; ph.innerHTML = `<div class="thumb"></div><div class="cap">Drawing…<small>${escapeHtml(desc)}</small></div>`; grid.prepend(ph); } }
    const ids = await runJob(job, $("#make-job"));
    await loadLibrary();
    renderRecent();
    if (ids && ids.length === 1) openDetail(ids[0]);
  } catch (e) { toast(e.message, true); renderRecent(); }
  finally { $("#go").disabled = false; }
};
$("#desc").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || !e.shiftKey)) { e.preventDefault(); $("#go").click(); } });

// tileset form
let tStyle = "pixel";
$("#t-go").onclick = async () => {
  $("#t-go").disabled = true;
  try {
    const { job } = await api("/api/tileset", { base: $("#t-base").value, top: $("#t-top").value, style: tStyle,
      size: +$("#t-size").value, colors: +$("#t-colors").value, roughness: +$("#t-rough").value });
    const id = await runJob(job, $("#t-job"));
    await loadLibrary(); renderRecent(); openDetail(id);
  } catch (e) { toast(e.message, true); }
  finally { $("#t-go").disabled = false; }
};

// ---------------------------------------------------------------------------
// library grid
async function loadLibrary() { LIB = await api("/api/library"); }
function tileEl(a) {
  const d = document.createElement("div");
  d.className = "tile";
  const img = a.kind === "tileset" ? "preview.png" : (a.animations && a.animations.idle ? a.animations.idle.frames[0] : "sprite.png");
  const n = Object.keys(a.animations || {}).length;
  d.innerHTML = `<div class="thumb checker"><img loading="lazy" src="/lib/${encodeURIComponent(a.id)}/${img}${cacheBust()}"></div>
    <div class="cap">${escapeHtml(a.name)}<small>${KIND_LABEL[a.kind] || a.kind} · ${a.width}×${a.height}${n ? ` · ${n} animation${n > 1 ? "s" : ""}` : ""}${a.engine === "demo" ? " · demo" : ""}</small></div>`;
  d.onclick = () => openDetail(a.id);
  // play the first animation while the mouse is over the tile
  const anims = Object.values(a.animations || {});
  if (a.kind !== "tileset" && anims.length) {
    const an = a.animations.walk || a.animations.idle || anims[0];
    const im = d.querySelector("img"); let t = null, i = 0;
    d.onmouseenter = () => { t = setInterval(() => { i = (i + 1) % an.frames.length; im.src = `/lib/${encodeURIComponent(a.id)}/${an.frames[i]}`; }, 1000 / (an.fps || 8)); };
    d.onmouseleave = () => { clearInterval(t); im.src = `/lib/${encodeURIComponent(a.id)}/${img}`; };
  }
  return d;
}
function escapeHtml(s) { return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])); }
function fillGrid(el, items, emptyMsg) {
  el.innerHTML = "";
  if (!items.length) { el.innerHTML = `<div class="empty">${emptyMsg}</div>`; return; }
  items.forEach((a) => el.appendChild(tileEl(a)));
}
function renderRecent() {
  if (view === "tileset") return fillGrid($("#t-recent"), LIB.filter((a) => a.kind === "tileset").slice(0, 12), "Nothing yet. Your tilesets will appear here.");
  const kinds = (VIEW_INFO[view] || {}).kinds || [];
  fillGrid($("#recent"), LIB.filter((a) => kinds.includes(a.kind)).slice(0, 12), "Nothing yet. Describe something above and press Make it.");
}
let libFilter = "all";
function renderLibrary() {
  chips($("#lib-filter"), [["all", "All"], ["character", "Characters"], ["item", "Items"], ["prop", "Props"], ["ui", "UI"], ["tileset", "Tilesets"], ["background", "Backgrounds"]], libFilter, (k) => { libFilter = k; renderLibrary(); });
  const q = $("#lib-search").value.toLowerCase();
  fillGrid($("#library"), LIB.filter((a) => (libFilter === "all" || a.kind === libFilter) && (!q || a.name.toLowerCase().includes(q))), "No sprites here yet.");
}
$("#lib-search").oninput = renderLibrary;
$("#open-lib").onclick = $("#open-lib2").onclick = () => api("/api/open_library", {});

// ---------------------------------------------------------------------------
// detail panel
let cur = null;          // asset json
let curAnim = null;      // animation name or null (= still sprite)
let frames = [];         // HTMLImageElements
let frameIdx = 0, playing = true, playTimer = null;

async function openDetail(id) {
  cur = await api(`/api/asset/${encodeURIComponent(id)}`);
  $("#detail").hidden = false;
  $("#d-name").value = cur.name;
  $("#d-kind").textContent = (KIND_LABEL[cur.kind] || cur.kind) + ` · ${cur.width}×${cur.height}` + (cur.engine === "demo" ? " · demo picture" : "");
  const isChar = ["character", "prop", "item"].includes(cur.kind);
  $("#anim-box").hidden = !isChar;
  $("#remix-box").hidden = cur.kind === "tileset";
  $("#send-msg").textContent = "";
  const base = `/api/export/${encodeURIComponent(cur.id)}`;
  $("#dl-png").href = `${base}/png`; $("#dl-sheet").href = `${base}/sheet.png`; $("#dl-json").href = `${base}/sheet.json`;
  $("#dl-pkg").href = `${base}/unitypackage`;
  renderAnimButtons();
  const names = Object.keys(cur.animations);
  await selectAnim(cur.kind === "tileset" ? "__preview" : names.includes("idle") ? "idle" : names[0] || null);
}
function closeDetail() { $("#detail").hidden = true; clearInterval(playTimer); loadLibrary().then(() => { renderRecent(); if (view === "library") renderLibrary(); }); }
$("#d-close").onclick = closeDetail;
$("#detail").addEventListener("mousedown", (e) => { if (e.target.id === "detail") closeDetail(); });
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { if (!$("#editor").hidden) closeEditor(); else if (!$("#detail").hidden) closeDetail(); } });
$("#d-name").onchange = async () => { cur = await api(`/api/asset/${cur.id}/rename`, { name: $("#d-name").value }); };

function renderAnimButtons() {
  const box = $("#anim-buttons");
  box.innerHTML = "";
  const ai = STATUS.engine === "ai";
  for (const [key, p] of Object.entries(STATUS.presets)) {
    const b = document.createElement("button");
    const has = !!cur.animations[key];
    b.className = has ? "has" : "";
    b.innerHTML = `${has ? "↻ " : "+ "}${p.label}`;
    b.title = has ? "Make this animation again" : "Add this animation";
    b.onclick = () => makeAnim(key);
    box.appendChild(b);
  }
  $("#anim-ai-row").hidden = !ai;
  renderViews();
  $("#add-left").hidden = !Object.keys(cur.animations).some((k) => !k.endsWith("_left"));
  $("#anim-hint").textContent = "Animations are built from your sprite in a few seconds and keep it exactly the same: legs step, robes swing, the body bobs." +
    (ai ? " Tick the box below to have the AI redraw each frame instead." : "");
  const tabs = [];
  if (cur.kind === "tileset") tabs.push(["__preview", "Sample map"], ["__sheet", "All tiles"]);
  else tabs.push(["__still", "Sprite"]);
  const label = (k) => { const b = k.replace(/_left$/, ""); const l = STATUS.presets[b] ? STATUS.presets[b].label.split(" (")[0] : b; return k.endsWith("_left") ? `${l} ←` : l; };
  for (const k of Object.keys(cur.animations)) tabs.push([k, label(k)]);
  chips($("#d-anims"), tabs, curAnim || (cur.kind === "tileset" ? "__preview" : "__still"), (k) => selectAnim(k));
}

async function makeAnim(key) {
  try {
    const { job } = await api("/api/animate", { id: cur.id, preset: key, use_ai: $("#anim-ai").checked });
    await runJob(job, $("#d-job"));
    cur = await api(`/api/asset/${cur.id}`);
    renderAnimButtons();
    await selectAnim(key);
  } catch (e) { toast(e.message, true); }
}

async function selectAnim(key) {
  clearInterval(playTimer);
  curAnim = key && !key.startsWith("__") ? key : null;
  let srcs;
  if (key === "__preview") srcs = ["preview.png"];
  else if (key === "__sheet") srcs = ["sprite.png"];
  else if (curAnim) srcs = cur.animations[curAnim].frames;
  else srcs = ["sprite.png"];
  frames = await Promise.all(srcs.map((s) => loadImg(`/lib/${encodeURIComponent(cur.id)}/${s}${cacheBust()}`)));
  frameIdx = 0;
  $$("#d-anims button").forEach((b) => b.classList.toggle("active", b.dataset.key === (key || "__still")));
  $("#dl-gif").href = `/api/export/${encodeURIComponent(cur.id)}/gif${curAnim ? `?anim=${curAnim}` : ""}`;
  $("#edit-go").closest(".box").hidden = cur.kind === "tileset";
  autoZoom();
  drawStrip();
  drawStage();
  if (frames.length > 1) {
    const fps = cur.animations[curAnim].fps || 8;
    playing = true;
    playTimer = setInterval(() => { if (playing) { frameIdx = (frameIdx + 1) % frames.length; drawStage(); } }, 1000 / fps);
  }
}
function autoZoom() {
  const f = frames[0]; if (!f) return;
  const z = Math.max(1, Math.min(12, Math.floor(Math.min(620 / f.width, 430 / f.height))));
  $("#zoom").value = z;
}
function drawStage() {
  const f = frames[frameIdx]; if (!f) return;
  const z = +$("#zoom").value, c = $("#stage-canvas");
  c.width = f.width * z; c.height = f.height * z;
  const g = c.getContext("2d"); g.imageSmoothingEnabled = false;
  g.clearRect(0, 0, c.width, c.height); g.drawImage(f, 0, 0, c.width, c.height);
  $$("#frame-strip canvas").forEach((x, i) => x.classList.toggle("sel", i === frameIdx));
}
function drawStrip() {
  const s = $("#frame-strip"); s.innerHTML = "";
  if (frames.length < 2) return;
  const play = document.createElement("button");
  play.textContent = "⏸"; play.className = "ghost";
  play.onclick = () => { playing = !playing; play.textContent = playing ? "⏸" : "▶"; };
  s.appendChild(play);
  frames.forEach((f, i) => {
    const c = document.createElement("canvas");
    const z = Math.max(1, Math.floor(48 / f.height));
    c.width = f.width * z; c.height = f.height * z;
    const g = c.getContext("2d"); g.imageSmoothingEnabled = false; g.drawImage(f, 0, 0, c.width, c.height);
    c.onclick = () => { playing = false; play.textContent = "▶"; frameIdx = i; drawStage(); };
    s.appendChild(c);
  });
  if (curAnim) {
    const del = document.createElement("button");
    del.textContent = "Remove animation"; del.className = "ghost danger";
    del.onclick = async () => { cur = await api(`/api/asset/${cur.id}/delete_animation`, { preset: curAnim }); renderAnimButtons(); selectAnim(null); };
    s.appendChild(del);
  }
}
$("#zoom").oninput = drawStage;
$("#bg").onchange = () => { const st = $("#stage"); st.className = "stage" + ($("#bg").value === "checker" ? " checker" : ` bg-${$("#bg").value}`); };

$("#remix-go").onclick = async () => {
  const change = $("#remix-text").value.trim();
  if (!change) { toast("Type what to change, e.g. “purple robe”.", true); return; }
  try {
    const { job } = await api("/api/remix", { id: cur.id, change });
    const nid = await runJob(job, $("#d-job"));
    $("#remix-text").value = "";
    await openDetail(nid);
  } catch (e) { toast(e.message, true); }
};
$("#send-unity").onclick = async () => {
  try {
    const r = await api(`/api/asset/${cur.id}/send_to_unity`, {});
    $("#send-msg").textContent = `Sent! Switch to Unity: it appears under Assets/SpriteForge (${r.written.length} files).`;
    toast("Sent to your Unity project.");
  } catch (e) { $("#send-msg").textContent = e.message; toast(e.message, true); }
};
$("#d-folder").onclick = () => api(`/api/asset/${cur.id}/open_folder`, {});
$("#d-delete").onclick = async () => {
  if (!confirm(`Delete “${cur.name}”? This can't be undone.`)) return;
  await api(`/api/asset/${cur.id}/delete`, {});
  closeDetail();
};

// ---------------------------------------------------------------------------
// pixel editor
let ed = null; // {canvas data, w, h, history}
let tool = "pen";
function openEditor() {
  const f = frames[frameIdx]; if (!f) return;
  const c = document.createElement("canvas"); c.width = f.width; c.height = f.height;
  const g = c.getContext("2d"); g.drawImage(f, 0, 0);
  ed = { w: f.width, h: f.height, data: g.getImageData(0, 0, f.width, f.height), history: [] };
  const sw = $("#e-palette"); sw.innerHTML = "";
  (cur.palette || []).forEach((p) => {
    const b = document.createElement("button");
    const hex = "#" + p.map((v) => v.toString(16).padStart(2, "0")).join("");
    b.style.background = hex; b.title = hex; b.onclick = () => ($("#e-color").value = hex);
    sw.appendChild(b);
  });
  $("#editor").hidden = false;
  drawEditor();
}
function closeEditor() { $("#editor").hidden = true; ed = null; }
function edZoom() { return Math.max(2, Math.min(24, Math.floor(Math.min(760 / ed.w, 520 / ed.h)))); }
function drawEditor() {
  const z = edZoom(), c = $("#e-canvas");
  c.width = ed.w * z; c.height = ed.h * z;
  const tmp = document.createElement("canvas"); tmp.width = ed.w; tmp.height = ed.h;
  tmp.getContext("2d").putImageData(ed.data, 0, 0);
  const g = c.getContext("2d"); g.imageSmoothingEnabled = false;
  g.clearRect(0, 0, c.width, c.height); g.drawImage(tmp, 0, 0, c.width, c.height);
  if (z >= 6) {
    g.strokeStyle = "rgba(255,255,255,.07)"; g.beginPath();
    for (let x = 0; x <= ed.w; x++) { g.moveTo(x * z + .5, 0); g.lineTo(x * z + .5, c.height); }
    for (let y = 0; y <= ed.h; y++) { g.moveTo(0, y * z + .5); g.lineTo(c.width, y * z + .5); }
    g.stroke();
  }
}
function hexToRgb(h) { return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); }
function setPx(x, y, rgba) { const i = (y * ed.w + x) * 4; for (let k = 0; k < 4; k++) ed.data.data[i + k] = rgba[k]; }
function getPx(x, y) { const i = (y * ed.w + x) * 4; return [...ed.data.data.slice(i, i + 4)]; }
function applyTool(e, first) {
  const r = $("#e-canvas").getBoundingClientRect(), z = edZoom();
  const x = Math.floor((e.clientX - r.left) / z), y = Math.floor((e.clientY - r.top) / z);
  if (x < 0 || y < 0 || x >= ed.w || y >= ed.h) return;
  if (first) { ed.history.push(new ImageData(new Uint8ClampedArray(ed.data.data), ed.w, ed.h)); if (ed.history.length > 50) ed.history.shift(); }
  if (tool === "pen") setPx(x, y, [...hexToRgb($("#e-color").value), 255]);
  else if (tool === "erase") setPx(x, y, [0, 0, 0, 0]);
  else if (tool === "pick") { const p = getPx(x, y); if (p[3]) $("#e-color").value = "#" + p.slice(0, 3).map((v) => v.toString(16).padStart(2, "0")).join(""); }
  else if (tool === "fill" && first) {
    const target = getPx(x, y).join(","), col = [...hexToRgb($("#e-color").value), 255];
    if (target === col.join(",")) return;
    const st = [[x, y]];
    while (st.length) {
      const [cx, cy] = st.pop();
      if (cx < 0 || cy < 0 || cx >= ed.w || cy >= ed.h || getPx(cx, cy).join(",") !== target) continue;
      setPx(cx, cy, col); st.push([cx + 1, cy], [cx - 1, cy], [cx, cy + 1], [cx, cy - 1]);
    }
  }
  drawEditor();
}
let drawing = false;
$("#e-canvas").addEventListener("pointerdown", (e) => { drawing = true; applyTool(e, true); });
window.addEventListener("pointermove", (e) => { if (drawing && (tool === "pen" || tool === "erase")) applyTool(e, false); });
window.addEventListener("pointerup", () => (drawing = false));
$$("#e-tools button").forEach((b) => (b.onclick = () => { tool = b.dataset.tool; $$("#e-tools button").forEach((x) => x.classList.toggle("active", x === b)); }));
$("#e-undo").onclick = () => { if (ed.history.length) { ed.data = ed.history.pop(); drawEditor(); } };
$("#edit-go").onclick = openEditor;
$("#e-close").onclick = $("#e-cancel").onclick = closeEditor;
$("#e-save").onclick = async () => {
  const c = document.createElement("canvas"); c.width = ed.w; c.height = ed.h;
  c.getContext("2d").putImageData(ed.data, 0, 0);
  const png = c.toDataURL("image/png");
  await api(`/api/asset/${cur.id}/frame`, curAnim ? { png, preset: curAnim, index: frameIdx } : { png });
  closeEditor();
  const keep = frameIdx;
  await selectAnim(curAnim);
  frameIdx = keep; drawStage();
  toast("Saved.");
};

// ---------------------------------------------------------------------------
// settings
function fillSettings() {
  $("#unity-project").value = STATUS.settings.unity_project || "";
  $("#ppu").value = STATUS.settings.pixels_per_unit || 32;
}
$("#save-settings").onclick = async () => {
  try {
    STATUS.settings = await api("/api/settings", { unity_project: $("#unity-project").value.trim(), pixels_per_unit: +$("#ppu").value });
    $("#settings-saved").textContent = "Saved.";
    setTimeout(() => ($("#settings-saved").textContent = ""), 2500);
  } catch (e) { toast(e.message, true); }
};

// ---------------------------------------------------------------------------
// start
(async function init() {
  try {
    await refreshStatus();
    const styles = Object.entries(STATUS.styles);
    chips($("#styles"), styles, makeStyle, (k) => { makeStyle = k; applyStyle(); });
    chips($("#t-styles"), styles, tStyle, (k) => { tStyle = k; applyTileStyle(); });
    await loadLibrary();
    showView("character");
    fetch("/api/ping");
  } catch (e) {
    document.body.innerHTML = `<p style="padding:40px">Couldn't start: ${escapeHtml(e.message)}</p>`;
  }
})();


// ---------------------------------------------------------------------------
// importing pictures made elsewhere
function readAsDataURL(file) {
  return new Promise((ok, bad) => { const r = new FileReader(); r.onload = () => ok(r.result); r.onerror = bad; r.readAsDataURL(file); });
}
async function importFiles(list) {
  const files = [];
  for (const f of list) {
    if (!/\.(png|gif|webp|jpe?g|bmp|json|zip)$/i.test(f.name)) continue;
    files.push({ name: f.webkitRelativePath || f.name, data: await readAsDataURL(f) });
  }
  if (!files.length) { const b = $("#import-progress"); b.hidden = false; b.querySelector("span").textContent = "No pictures found there."; return; }
  const box = $("#import-progress");
  const { job } = await api("/api/import", { files });
  const r = await runJob(job, box);
  await loadLibrary(); renderRecent(); renderLibrary();
  box.hidden = false;
  box.querySelector("i").style.width = "100%";
  box.querySelector("span").textContent = `Imported ${r.ids.length} sprite(s)` + (r.skipped.length ? `, skipped ${r.skipped.length}` : "");
}
$("#import-files").onclick = () => $("#import-input").click();
$("#import-folder").onclick = () => $("#import-dir").click();
$("#import-input").onchange = (e) => { importFiles(e.target.files); e.target.value = ""; };
$("#import-dir").onchange = (e) => { importFiles(e.target.files); e.target.value = ""; };

$("#add-left").onclick = async () => {
  try {
    cur = await api(`/api/asset/${cur.id}/add_left`, {});
    renderAnimButtons();
    toast("Added left-facing copies (for example walk_left).");
  } catch (e) { toast(e.message, true); }
};

// side-on versions picked from turnaround sheets
function renderViews() {
  const box = $("#side-views");
  box.innerHTML = "";
  $("#side-box").hidden = cur.kind !== "character" || STATUS.engine !== "ai";
  for (const v of cur.views || []) {
    const d = document.createElement("div");
    d.className = "tile";
    d.innerHTML = `<div class="thumb checker"><img src="/lib/${encodeURIComponent(cur.id)}/${v.file}${cacheBust()}"></div>
      <div class="cap"><button class="use">Use this</button> <button class="ghost flip" title="Use it mirrored, so it faces right">⇆ Mirrored</button></div>`;
    const use = async (flip) => {
      try {
        const { id } = await api(`/api/asset/${cur.id}/adopt_view`, { index: v.index, flip });
        toast("Made an angled copy. Now add a Walk to it.");
        await loadLibrary(); renderRecent(); openDetail(id);
      } catch (e) { toast(e.message, true); }
    };
    d.querySelector(".use").onclick = (e) => { e.stopPropagation(); use(false); };
    d.querySelector(".flip").onclick = (e) => { e.stopPropagation(); use(true); };
    box.appendChild(d);
  }
}
$("#side-go").onclick = async () => {
  $("#side-go").disabled = true;
  try {
    const { job } = await api(`/api/asset/${cur.id}/side_views`, { sheets: 3 });
    await runJob(job, $("#side-job"));
    cur = await api(`/api/asset/${cur.id}`);
    renderViews();
    if (!(cur.views || []).length) toast("No clear figures this time. Try again.", true);
  } catch (e) { toast(e.message, true); }
  finally { $("#side-go").disabled = false; }
};
