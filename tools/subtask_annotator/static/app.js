"use strict";

// ============================================================================
// 通用
// ============================================================================

const $ = (sel) => document.querySelector(sel);
const HEARTBEAT_MS = 60 * 1000;

let META = null; // /api/meta
let SUB_BY_ID = new Map(); // subtask id -> {id, text, end_state, order}

function getUser() {
  return localStorage.getItem("annotator.user") || "";
}

// 用页面内的输入框问名字（不用 prompt()，有些浏览器环境禁用了它）
function askUser(force = false) {
  const current = getUser();
  $("#user-btn").textContent = current || "（未填写）";
  if (current && !force) return Promise.resolve(current);
  return new Promise((resolve) => {
    const dlg = $("#user-dialog");
    const input = $("#user-input");
    input.value = current;
    dlg.hidden = false;
    input.focus();
    const done = () => {
      const name = input.value.trim().slice(0, 32);
      if (!name) { input.focus(); return; }
      localStorage.setItem("annotator.user", name);
      $("#user-btn").textContent = name;
      dlg.hidden = true;
      $("#user-ok").onclick = null;
      input.onkeydown = null;
      resolve(name);
    };
    $("#user-ok").onclick = done;
    input.onkeydown = (e) => { if (e.key === "Enter") done(); };
  });
}

async function api(path, body) {
  const opts = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  let data = {};
  try { data = await res.json(); } catch (_) { /* 非 JSON */ }
  if (!res.ok) {
    const err = new Error(data.error || `HTTP ${res.status}`);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function fmtTime(sec) {
  const m = Math.floor(sec / 60);
  const s = sec - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
}

function subColor(id) {
  const sub = SUB_BY_ID.get(id);
  if (!sub) return "#9ca3af";
  const hue = (sub.order * 137.508) % 360;
  return `hsl(${hue.toFixed(0)}, 55%, 45%)`;
}

// 界面上直接用 subtasks.yaml 里的 id 作编号（0、1、2 …），按数字键选择
function subLabel(id) {
  const sub = SUB_BY_ID.get(id);
  return sub ? `${sub.id}. ${sub.text}` : "（未选择）";
}

// ============================================================================
// 路由
// ============================================================================

let currentView = null;

async function route() {
  const m = location.hash.match(/^#\/ep\/(\d+)$/);
  if (currentView === "editor") await Editor.leave();
  if (m) {
    currentView = "editor";
    $("#list-view").hidden = true;
    $("#editor-view").hidden = false;
    await Editor.open(parseInt(m[1], 10));
  } else {
    currentView = "list";
    $("#editor-view").hidden = true;
    $("#list-view").hidden = false;
    await List.refresh();
  }
}

// ============================================================================
// 列表页
// ============================================================================

const List = {
  filter: "all",
  timer: null,

  init() {
    document.querySelectorAll(".filters button").forEach((b) => {
      b.addEventListener("click", () => {
        document.querySelectorAll(".filters button").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        this.filter = b.dataset.filter;
        this.refresh();
      });
    });
    this.timer = setInterval(() => { if (currentView === "list") this.refresh(); }, 10000);
  },

  status(ep) {
    if (ep.locked_by) return "editing";
    return ep.done ? "done" : "todo";
  },

  async refresh() {
    let eps;
    try {
      eps = await api("/api/episodes");
    } catch (e) {
      $("#counts").textContent = "加载失败：" + e.message;
      return;
    }
    const counts = { todo: 0, editing: 0, done: 0 };
    eps.forEach((ep) => counts[this.status(ep)]++);
    $("#counts").innerHTML =
      `<span>共 <b>${eps.length}</b></span>` +
      `<span class="status-todo">未标注 <b>${counts.todo}</b></span>` +
      `<span class="status-editing">编辑中 <b>${counts.editing}</b></span>` +
      `<span class="status-done">已完成 <b>${counts.done}</b></span>`;

    const names = { todo: "未标注", editing: "编辑中", done: "已完成" };
    const rows = eps
      .filter((ep) => this.filter === "all" || this.status(ep) === this.filter)
      .map((ep) => {
        const st = this.status(ep);
        const doneNote = st === "editing" && ep.done ? "（之前已完成）" : "";
        return `<tr>
          <td>${ep.episode}</td>
          <td>${ep.length}</td>
          <td>${fmtTime(ep.length / META.fps)}</td>
          <td class="status-${st}">${names[st]}${doneNote}</td>
          <td>${ep.done ? ep.segments : ""}</td>
          <td>${ep.locked_by ? escapeHtml(ep.locked_by) : ""}</td>
          <td><a class="link-btn" href="#/ep/${ep.episode}">${st === "editing" && ep.locked_by !== getUser() ? "查看" : "打开"}</a></td>
        </tr>`;
      });
    $("#ep-rows").innerHTML = rows.join("");
  },
};

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ============================================================================
// 编辑页
// ============================================================================

const Editor = {
  ep: null, // /api/episodes/<n> 的返回
  segments: [], // [{start, subtask_id}]，按 start 排序；end 由下一段的 start 推出
  readonly: true,
  dirty: false,
  selectedBoundary: null, // 被选中的段下标（该段的起点就是边界），>= 1
  videos: [], // [{el, from, to, key}]
  frame: 0,
  playing: false,
  rafId: null,
  heartbeatTimer: null,
  lastActivity: 0,
  lastHeartbeat: 0,
  drag: null,

  init() {
    $("#btn-play").addEventListener("click", () => this.togglePlay());
    document.querySelectorAll(".transport [data-step]").forEach((b) => {
      b.addEventListener("click", () => this.step(parseInt(b.dataset.step, 10)));
    });
    document.querySelectorAll(".transport [data-sec]").forEach((b) => {
      b.addEventListener("click", () => this.step(Math.round(parseFloat(b.dataset.sec) * META.fps)));
    });
    $("#speed").addEventListener("change", (e) => {
      this.videos.forEach((v) => { v.el.playbackRate = parseFloat(e.target.value); });
    });
    $("#btn-split").addEventListener("click", () => this.split());
    $("#btn-delete-boundary").addEventListener("click", () => this.deleteBoundary());
    $("#btn-save").addEventListener("click", () => this.save());

    const tl = $("#timeline");
    tl.addEventListener("mousedown", (e) => this.onTimelineDown(e));
    window.addEventListener("mousemove", (e) => this.onTimelineMove(e));
    window.addEventListener("mouseup", () => this.onTimelineUp());

    document.addEventListener("keydown", (e) => this.onKey(e));
    ["mousedown", "keydown"].forEach((t) => document.addEventListener(t, () => { this.lastActivity = Date.now(); }));

    window.addEventListener("beforeunload", (e) => {
      if (currentView === "editor" && this.dirty && !this.readonly) {
        e.preventDefault();
        e.returnValue = "";
      }
    });
    window.addEventListener("pagehide", () => this.releaseLockBeacon());
  },

  // ---------------------------------------------------------------- 打开 / 离开

  async open(epIndex) {
    this.reset();
    $("#ed-title").textContent = `Episode ${epIndex}`;
    this.setMsg("加载中…");
    try {
      this.ep = await api(`/api/episodes/${epIndex}`);
    } catch (e) {
      this.setMsg("加载失败：" + e.message, "error");
      return;
    }
    this.segments = this.ep.segments.map((s) => ({ start: s.start, subtask_id: s.subtask_id }));
    $("#ed-title").textContent =
      `Episode ${epIndex} · ${this.ep.length} 帧 · ${fmtTime(this.ep.length / this.ep.fps)}`;
    await this.acquireLock();

    this.buildVideos();
    this.render();
    this.setMsg("");
    this.heartbeatTimer = setInterval(() => this.heartbeat(), HEARTBEAT_MS);
  },

  reset() {
    this.stopLoop();
    clearInterval(this.heartbeatTimer);
    this.ep = null;
    this.segments = [];
    this.readonly = true;
    this.dirty = false;
    this.selectedBoundary = null;
    this.frame = 0;
    this.playing = false;
    this.videos.forEach((v) => { v.el.pause(); v.el.removeAttribute("src"); v.el.load(); });
    this.videos = [];
    $("#videos").innerHTML = "";
    $("#seg-rows").innerHTML = "";
    $("#tl-segments").innerHTML = "";
    $("#warnings").innerHTML = "";
  },

  async leave() {
    if (!this.ep) return;
    if (this.dirty && !this.readonly && !confirm("有未保存的修改，确定离开吗？")) {
      // 留在当前页：把 hash 改回来（不会触发重复加载，因为 route 会再走一遍 open）
      history.replaceState(null, "", `#/ep/${this.ep.episode}`);
      throw new Error("stay");
    }
    if (!this.readonly) {
      try { await api(`/api/episodes/${this.ep.episode}/unlock`, { user: getUser() }); } catch (_) { /* 忽略 */ }
    }
    this.reset();
  },

  releaseLockBeacon() {
    if (!this.ep || this.readonly) return;
    const blob = new Blob([JSON.stringify({ user: getUser() })], { type: "application/json" });
    navigator.sendBeacon(`/api/episodes/${this.ep.episode}/unlock`, blob);
  },

  // ---------------------------------------------------------------- 锁

  async acquireLock() {
    try {
      await api(`/api/episodes/${this.ep.episode}/lock`, { user: getUser() });
      this.setReadonly(false);
    } catch (e) {
      const holder = e.data && e.data.locked_by;
      this.setReadonly(true, holder ? `${holder} 正在编辑这条 episode，你现在是只读模式。` : "获取编辑锁失败：" + e.message);
    }
  },

  async heartbeat() {
    if (!this.ep || this.readonly) return;
    // 只有最近有操作时才续期：30 分钟无操作后服务端会自动释放锁
    if (this.lastActivity <= this.lastHeartbeat) return;
    this.lastHeartbeat = Date.now();
    try {
      await api(`/api/episodes/${this.ep.episode}/heartbeat`, { user: getUser() });
    } catch (e) {
      const holder = e.data && e.data.locked_by;
      this.setReadonly(true, `编辑锁已失效${holder ? `，${holder} 正在编辑` : ""}。未保存的修改无法提交。`);
    }
  },

  setReadonly(ro, reason = "") {
    this.readonly = ro;
    const banner = $("#readonly-banner");
    banner.hidden = !ro;
    banner.textContent = reason;
    const lock = $("#ed-lock");
    lock.textContent = ro ? "只读" : "你持有编辑锁";
    lock.className = "badge " + (ro ? "other" : "mine");
    ["#btn-save", "#btn-split", "#btn-delete-boundary"].forEach((s) => { $(s).disabled = ro; });
    this.renderSegments();
  },

  // ---------------------------------------------------------------- 视频

  buildVideos() {
    const box = $("#videos");
    box.innerHTML = "";
    this.videos = Object.entries(this.ep.videos).map(([key, v]) => {
      const cell = document.createElement("div");
      cell.className = "video-cell";
      const el = document.createElement("video");
      el.preload = "auto";
      el.muted = true;
      el.playsInline = true;
      el.src = v.url;
      el.playbackRate = parseFloat($("#speed").value);
      const label = document.createElement("span");
      label.className = "cam-label";
      label.textContent = key.replace(/^observation\.images\./, "");
      cell.append(el, label);
      box.append(cell);
      const entry = { key, el, from: v.from, to: v.to };
      el.addEventListener("loadedmetadata", () => this.seekVideo(entry, this.frame), { once: true });
      el.addEventListener("click", () => this.togglePlay());
      return entry;
    });
  },

  // 帧 f 的显示区间是 [from + f/fps, from + (f+1)/fps)，跳到中点最稳
  timeOf(v, f) {
    return v.from + (f + 0.5) / this.ep.fps;
  },

  frameOf(v) {
    const f = Math.floor((v.el.currentTime - v.from) * this.ep.fps + 1e-3);
    return Math.min(Math.max(f, 0), this.ep.length - 1);
  },

  seekVideo(v, f) {
    v.el.currentTime = this.timeOf(v, f);
  },

  seek(f) {
    f = Math.min(Math.max(Math.round(f), 0), this.ep.length - 1);
    this.frame = f;
    this.videos.forEach((v) => this.seekVideo(v, f));
    this.renderPlayhead();
  },

  step(n) {
    if (this.playing) this.pause();
    this.seek(this.frame + n);
  },

  togglePlay() {
    if (this.playing) this.pause(); else this.play();
  },

  play() {
    if (!this.videos.length) return;
    if (this.frame >= this.ep.length - 1) this.seek(0);
    this.playing = true;
    $("#btn-play").textContent = "❚❚";
    this.videos.forEach((v) => v.el.play().catch(() => {}));
    this.startLoop();
  },

  pause() {
    this.playing = false;
    $("#btn-play").textContent = "▶";
    this.videos.forEach((v) => v.el.pause());
    this.stopLoop();
    if (this.videos.length) this.seek(this.frameOf(this.videos[0]));
  },

  startLoop() {
    this.stopLoop();
    const tick = () => {
      if (!this.playing) return;
      const master = this.videos[0];
      const f = this.frameOf(master);
      // 播到本 episode 末尾就停，不让它播进同一个 mp4 里的下一条 episode
      if (master.el.currentTime >= master.to - 0.5 / this.ep.fps) {
        this.pause();
        this.seek(this.ep.length - 1);
        return;
      }
      // 其他相机跟随主相机，偏差超过 2 帧就校正
      for (let i = 1; i < this.videos.length; i++) {
        const v = this.videos[i];
        if (Math.abs(this.frameOf(v) - f) > 2) this.seekVideo(v, f);
      }
      if (f !== this.frame) {
        this.frame = f;
        this.renderPlayhead();
      }
      this.rafId = requestAnimationFrame(tick);
    };
    this.rafId = requestAnimationFrame(tick);
  },

  stopLoop() {
    if (this.rafId) cancelAnimationFrame(this.rafId);
    this.rafId = null;
  },

  // ---------------------------------------------------------------- 段落编辑

  segEnd(i) {
    return i + 1 < this.segments.length ? this.segments[i + 1].start : this.ep.length;
  },

  segIndexAt(f) {
    let idx = 0;
    for (let i = 0; i < this.segments.length; i++) if (this.segments[i].start <= f) idx = i;
    return idx;
  },

  // 数字键：把当前帧所在段设成对应 id 的子任务
  setCurrentSubtask(id) {
    if (this.readonly) return;
    if (!SUB_BY_ID.has(id)) {
      this.setMsg(`没有 id 为 ${id} 的子任务`, "error");
      return;
    }
    this.segments[this.segIndexAt(this.frame)].subtask_id = id;
    this.markDirty();
  },

  split() {
    if (this.readonly) return;
    const f = this.frame;
    const i = this.segIndexAt(f);
    if (this.segments[i].start === f) {
      this.setMsg("当前帧已经是边界", "error");
      return;
    }
    // 新段不预填，由标注人自己选（下拉框或数字键）
    this.segments.splice(i + 1, 0, { start: f, subtask_id: null });
    this.selectedBoundary = i + 1;
    this.markDirty();
  },

  deleteBoundary() {
    if (this.readonly || this.selectedBoundary === null) return;
    // 删除边界 = 这一段并入前一段，保留前一段的子任务
    this.segments.splice(this.selectedBoundary, 1);
    this.selectedBoundary = null;
    this.markDirty();
  },

  setStart(i, f) {
    if (this.readonly || i <= 0) return;
    const lo = this.segments[i - 1].start + 1;
    const hi = this.segEnd(i) - 1;
    this.segments[i].start = Math.min(Math.max(f, lo), hi);
    this.markDirty();
  },

  setSubtask(i, id) {
    if (this.readonly) return;
    this.segments[i].subtask_id = id === "" ? null : parseInt(id, 10);
    this.markDirty();
  },

  markDirty() {
    this.dirty = true;
    this.setMsg("有未保存的修改");
    this.render();
  },

  async save() {
    if (this.readonly || !this.ep) return;
    const errors = this.validate().filter((w) => w.level === "err");
    if (errors.length) {
      this.setMsg("有错误，不能保存：" + errors[0].text, "error");
      return;
    }
    const btn = $("#btn-save");
    btn.disabled = true;
    this.setMsg("保存中…");
    try {
      const res = await api(`/api/episodes/${this.ep.episode}/save`, {
        user: getUser(),
        segments: this.segments.map((s) => ({ start: s.start, subtask_id: s.subtask_id })),
      });
      this.dirty = false;
      this.setMsg(`已保存（${res.segments} 段）`, "ok");
    } catch (e) {
      this.setMsg("保存失败：" + e.message, "error");
    } finally {
      btn.disabled = this.readonly;
    }
  },

  validate() {
    const out = [];
    const minFrames = Math.round(this.ep.fps * 1);
    this.segments.forEach((s, i) => {
      if (s.subtask_id === null || !SUB_BY_ID.has(s.subtask_id)) {
        out.push({ level: "err", text: `第 ${i + 1} 段没有选择子任务` });
      }
      if (this.segEnd(i) - s.start < minFrames) {
        out.push({ level: "warn", text: `第 ${i + 1} 段不足 1 秒，确认不是误操作` });
      }
      if (i > 0 && s.subtask_id !== null && s.subtask_id === this.segments[i - 1].subtask_id) {
        out.push({ level: "warn", text: `第 ${i} 段和第 ${i + 1} 段是同一个子任务，保存后会合并成一段` });
      }
    });
    return out;
  },

  // ---------------------------------------------------------------- 时间轴交互

  frameAtX(clientX) {
    const r = $("#timeline").getBoundingClientRect();
    const x = Math.min(Math.max(clientX - r.left, 0), r.width);
    return Math.min(Math.round((x / r.width) * this.ep.length), this.ep.length - 1);
  },

  onTimelineDown(e) {
    if (!this.ep) return;
    const handle = e.target.closest(".tl-boundary");
    if (handle) {
      const i = parseInt(handle.dataset.index, 10);
      this.selectedBoundary = i;
      if (!this.readonly) this.drag = { kind: "boundary", index: i };
      this.render();
    } else {
      this.drag = { kind: "scrub" };
      if (this.playing) this.pause();
      this.seek(this.frameAtX(e.clientX));
    }
    e.preventDefault();
  },

  onTimelineMove(e) {
    if (!this.drag) return;
    const f = this.frameAtX(e.clientX);
    if (this.drag.kind === "scrub") {
      this.seek(f);
    } else {
      this.setStart(this.drag.index, f);
      this.seek(this.segments[this.drag.index].start);
    }
  },

  onTimelineUp() {
    this.drag = null;
  },

  onKey(e) {
    if (currentView !== "editor" || !this.ep) return;
    const tag = (e.target.tagName || "").toLowerCase();
    if (tag === "input" || tag === "textarea") return;
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
      e.preventDefault();
      this.save();
      return;
    }
    if (tag === "select" && ["ArrowUp", "ArrowDown"].includes(e.key)) return;
    const big = Math.round(this.ep.fps);
    switch (e.key) {
      case " ": e.preventDefault(); this.togglePlay(); break;
      case "ArrowLeft": e.preventDefault(); this.step(e.shiftKey ? -big : -1); break;
      case "ArrowRight": e.preventDefault(); this.step(e.shiftKey ? big : 1); break;
      case "b": case "B": e.preventDefault(); this.split(); break;
      case "Delete": case "Backspace": e.preventDefault(); this.deleteBoundary(); break;
      default:
        if (/^[0-9]$/.test(e.key) && !e.ctrlKey && !e.metaKey && !e.altKey) {
          e.preventDefault();
          this.setCurrentSubtask(parseInt(e.key, 10));
        }
        break;
    }
  },

  // ---------------------------------------------------------------- 渲染

  setMsg(text, kind = "") {
    const el = $("#ed-msg");
    el.textContent = text;
    el.className = "msg " + kind;
  },

  render() {
    if (!this.ep) return;
    this.renderTimeline();
    this.renderSegments();
    this.renderPlayhead();
    $("#warnings").innerHTML = this.validate()
      .map((w) => `<div class="${w.level}">${escapeHtml(w.text)}</div>`)
      .join("");
  },

  renderTimeline() {
    const len = this.ep.length;
    const html = [];
    this.segments.forEach((s, i) => {
      const left = (s.start / len) * 100;
      const width = ((this.segEnd(i) - s.start) / len) * 100;
      const unlabeled = s.subtask_id === null;
      const style = `left:${left}%;width:${width}%;${unlabeled ? "" : `background:${subColor(s.subtask_id)}`}`;
      const sub = SUB_BY_ID.get(s.subtask_id);
      html.push(
        `<div class="tl-seg${unlabeled ? " unlabeled" : ""}" data-seg="${i}" style="${style}" ` +
        `title="${escapeHtml(subLabel(s.subtask_id))}">${sub ? sub.id : "?"}</div>`
      );
      if (i > 0) {
        html.push(
          `<div class="tl-boundary${this.selectedBoundary === i ? " selected" : ""}" data-index="${i}" ` +
          `style="left:${left}%" title="边界：第 ${s.start} 帧"></div>`
        );
      }
    });
    $("#tl-segments").innerHTML = html.join("");
  },

  renderSegments() {
    if (!this.ep) return;
    const options = ['<option value="">（未选择）</option>']
      .concat(META.subtasks.map((s) => `<option value="${s.id}">${escapeHtml(subLabel(s.id))}</option>`))
      .join("");
    const dis = this.readonly ? "disabled" : "";
    $("#seg-rows").innerHTML = this.segments.map((s, i) => {
      const end = this.segEnd(i);
      return `<tr data-seg="${i}">
        <td><span class="swatch" style="background:${subColor(s.subtask_id)}"></span>${i + 1}</td>
        <td class="num">${s.start}</td>
        <td class="num">${end}</td>
        <td class="num">${((end - s.start) / this.ep.fps).toFixed(1)}s</td>
        <td><select data-sub="${i}" ${dis}>${options}</select></td>
        <td>
          <button data-goto="${i}" title="跳到这一段的起点">跳转</button>
          ${i > 0 ? `<button data-here="${i}" title="把这一段的起点设为当前帧" ${dis}>起点=当前帧</button>` : ""}
        </td>
      </tr>`;
    }).join("");
    this.segments.forEach((s, i) => {
      $(`#seg-rows select[data-sub="${i}"]`).value = s.subtask_id === null ? "" : String(s.subtask_id);
    });
    $("#seg-rows").querySelectorAll("select[data-sub]").forEach((el) => {
      el.addEventListener("change", (e) => this.setSubtask(parseInt(el.dataset.sub, 10), e.target.value));
    });
    $("#seg-rows").querySelectorAll("button[data-goto]").forEach((el) => {
      el.addEventListener("click", () => {
        if (this.playing) this.pause();
        this.seek(this.segments[parseInt(el.dataset.goto, 10)].start);
      });
    });
    $("#seg-rows").querySelectorAll("button[data-here]").forEach((el) => {
      el.addEventListener("click", () => this.setStart(parseInt(el.dataset.here, 10), this.frame));
    });
    this.highlightCurrent();
  },

  renderPlayhead() {
    if (!this.ep) return;
    $("#tl-playhead").style.left = `${(this.frame / this.ep.length) * 100}%`;
    $("#frame-label").textContent =
      `帧 ${this.frame} / ${this.ep.length - 1}  ·  ${fmtTime(this.frame / this.ep.fps)}`;
    this.highlightCurrent();
  },

  highlightCurrent() {
    const cur = this.segIndexAt(this.frame);
    document.querySelectorAll("#seg-rows tr").forEach((tr) => {
      tr.classList.toggle("current", parseInt(tr.dataset.seg, 10) === cur);
    });
    document.querySelectorAll("#tl-segments .tl-seg").forEach((el) => {
      el.classList.toggle("current", parseInt(el.dataset.seg, 10) === cur);
    });
  },
};

// ============================================================================
// 启动
// ============================================================================

async function main() {
  await askUser();
  $("#user-btn").addEventListener("click", () => askUser(true));
  META = await api("/api/meta");
  META.subtasks.forEach((s, order) => SUB_BY_ID.set(s.id, { ...s, order }));
  $("#goal").textContent = META.goal ? `目标：${META.goal}` : "";
  $("#subtask-ref").innerHTML = META.subtasks
    .map((s) => `<li><b>${s.id}. ${escapeHtml(s.text)}</b><br>` +
      `<span class="end-state">结束状态：${escapeHtml(s.end_state || "—")}</span></li>`)
    .join("");

  List.init();
  Editor.init();
  window.addEventListener("hashchange", () => route().catch((e) => { if (e.message !== "stay") throw e; }));
  await route();
}

main().catch((e) => {
  document.body.insertAdjacentHTML("afterbegin", `<div class="banner">启动失败：${escapeHtml(e.message)}</div>`);
});
