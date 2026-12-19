from __future__ import annotations

import json
import mimetypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from typing import Any

try:
    from .phase_annotator import (
    PhaseConfig,
    PhaseDataset,
    atomic_json,
    labels_root,
    validate_segments,
        soft_warnings,
    )
except ImportError:
    from phase_annotator import (
        PhaseConfig, PhaseDataset, atomic_json,
        labels_root, validate_segments, soft_warnings,
    )


def _default_segments(ds, cfg, ep):
    intervals = ds.gripper_intervals(ep.index, cfg)
    out = []
    for n, r in enumerate(intervals):
        phase = "release_end" if n == len(intervals) - 1 and r["gripper"] == "open" else ("release_continue" if r["gripper"] == "open" else "grasp_incomplete")
        out.append({"start": r["start"], "end": r["end"], "phase": phase, "confidence": None, "evidence": ""})
    return out

def _load_label_or_default(ds, cfg, labels, ep):
    p = labels / "labels" / f"episode_{ep.index:06d}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"schema": "planner_phase/v1", "dataset": {"name": ds.root.name, "fps": ds.fps, "episode": ep.index, "length": ep.length}, "phases_sha256": cfg.sha256, "segments": _default_segments(ds, cfg, ep), "excluded": False, "exclude_reason": "", "review": {"status": "pending", "reviewer": "", "reviewed_at": "", "comment": ""}}


HTML = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Planner 阶段人工审阅</title>
<style>
*{box-sizing:border-box}body{margin:0;font:14px system-ui,sans-serif;color:#222}header{height:48px;padding:12px 16px;background:#243447;color:white;font-weight:600}main{display:flex;height:calc(100vh - 48px)}aside{width:280px;border-right:1px solid #ddd;overflow:auto;padding:8px}.ep{padding:8px;border-bottom:1px solid #eee;cursor:pointer}.ep:hover,.ep.active{background:#e8f1fb}.status{float:right;padding:2px 6px;border-radius:10px;font-size:12px}.pending{background:#fff1c2;color:#8a5a00}.approved{background:#d8f3dc;color:#176b2c}.rejected{background:#ffd6d6;color:#9b1c1c}.work{flex:1;overflow:auto;padding:12px}.videos{display:flex;gap:10px}.videos video{max-width:49%;background:#111}.toolbar{display:flex;gap:8px;align-items:center;flex-wrap:wrap;margin:10px 0}.toolbar input[type=range]{flex:1;min-width:260px}button{padding:6px 10px;border:1px solid #aaa;background:white;border-radius:4px;cursor:pointer}button:hover{background:#eef}.phase-buttons button{margin-right:5px}.phase-buttons .p0{border-color:#d77}.phase-buttons .p1{border-color:#d99}.phase-buttons .p2{border-color:#79c}.phase-buttons .p3{border-color:#4a8}.small{color:#666;font-size:12px}.warn{color:#a60}.ok{color:#18753b}table{border-collapse:collapse;width:100%;margin-top:8px}th,td{border:1px solid #ddd;padding:5px;text-align:left}tr.selected{background:#fff5cc}td input{width:100%}select{max-width:180px}.hidden{display:none}
</style></head><body><header>Planner 阶段人工审阅 <span id="goal"></span> <span id="lock" class="status rejected"></span></header><main><aside><div id="list">加载中…</div></aside><section class="work"><div id="empty">请从左侧选择 episode。</div><div id="editor" class="hidden"><h2 id="title"></h2><div id="criteria" class="small"></div><div class="videos"><video id="top" controls></video><video id="gel" controls></video></div><div class="toolbar"><button id="prev">上一帧</button><button id="next">下一帧</button><input id="frame" type="range" min="0" value="0"><span id="frameText"></span></div><div class="toolbar phase-buttons"><b>当前段阶段：</b><button class="p0" data-phase="grasp_incomplete">1 grasp_incomplete</button><button class="p1" data-phase="grasp_complete">2 grasp_complete</button><button class="p2" data-phase="release_continue">3 release_continue</button><button class="p3" data-phase="release_end">4 release_end</button><button id="split">在当前帧切分</button><button id="merge">删除当前段</button></div><table><thead><tr><th>#</th><th>起始帧</th><th>结束帧</th><th>阶段</th><th>evidence</th></tr></thead><tbody id="rows"></tbody></table><div class="toolbar"><button id="save">保存</button><button id="approve">批准</button><button id="reject">驳回</button><span id="msg"></span></div></div></section></main>
<script>
let meta=null, current=null, segments=[], frame=0, selected=0;
const $=s=>document.querySelector(s); const statusText=s=>({pending:'待审核',approved:'已批准',rejected:'已驳回'}[s]||s); const api=(u,o)=>fetch(u,o).then(async r=>{let x=await r.json();if(!r.ok)throw Error(x.error||r.status);return x});
function renderList(){let b=$('#list');b.innerHTML='';meta.episodes.forEach(e=>{let d=document.createElement('div');d.className='ep'+(current&&current.episode===e.episode?' active':'');d.innerHTML=`Episode ${e.episode} · ${e.length} 帧 <span class="status ${e.status}">${statusText(e.status)}</span>`;d.onclick=()=>loadEpisode(e.episode);b.append(d)})}
function activeIndex(){return segments.findIndex(s=>s.start<=frame&&frame<s.end)}
function render(){if(!current)return;let i=activeIndex();if(i>=0)selected=i;$('#frame').max=current.length-1;$('#frame').value=frame;$('#frameText').textContent=`帧 ${frame}/${current.length-1}`;$('#rows').innerHTML='';segments.forEach((s,n)=>{let tr=document.createElement('tr');tr.className=n===selected?'selected':'';tr.onclick=()=>{selected=n;frame=s.start;seek();render()};tr.innerHTML=`<td>${n+1}</td><td>${s.start}</td><td>${s.end}</td><td><select data-i="${n}">${meta.phases.map(p=>`<option value="${p.key}" ${p.key===s.phase?'selected':''}>${p.key}</option>`).join('')}</select></td><td><input data-e="${n}" value="${(s.evidence||'').replaceAll('"','&quot;')}"></td>`;$('#rows').append(tr)});document.querySelectorAll('select[data-i]').forEach(x=>x.onchange=()=>segments[+x.dataset.i].phase=x.value);document.querySelectorAll('input[data-e]').forEach(x=>x.onchange=()=>segments[+x.dataset.e].evidence=x.value)}
function updateFrameUI(){if(!current)return;$('#frame').max=current.length-1;$('#frame').value=frame;$('#frameText').textContent=`帧 ${frame}/${current.length-1}`;let i=activeIndex();if(i>=0)selected=i;document.querySelectorAll('#rows tr').forEach((tr,n)=>tr.classList.toggle('selected',n===selected))}
function syncPlaybackFrame(){if(!current)return;let top=$('#top'),gel=$('#gel');if(!Number.isFinite(top.currentTime))return;let end=current.video_to-1/current.fps;if(top.currentTime>=end){top.pause();gel.pause();top.currentTime=Math.max(current.video_from,end);gel.currentTime=Math.max(current.video_from,end);frame=current.length-1;updateFrameUI();return}let next=Math.max(0,Math.min(current.length-1,Math.round((top.currentTime-current.video_from)*current.fps)));if(next!==frame){frame=next;updateFrameUI()}if(gel.readyState>=1&&Math.abs(gel.currentTime-top.currentTime)>0.08)gel.currentTime=top.currentTime}
function bindPlayback(){let top=$('#top'),gel=$('#gel');top.ontimeupdate=syncPlaybackFrame;top.onplay=()=>gel.play().catch(()=>{});top.onpause=()=>gel.pause();gel.ontimeupdate=()=>{if(current&&gel.currentTime>=current.video_to-1/current.fps)gel.pause()}}
function seek(){let t=current.video_from+frame/current.fps;for(let id of ['top','gel']){let v=$('#'+id);if(v.readyState>=1)v.currentTime=t}updateFrameUI();render()}
async function loadEpisode(i){current=await api(`/api/episodes/${i}`);segments=current.label.segments.map(x=>({...x}));frame=0;selected=0;$('#empty').classList.add('hidden');$('#editor').classList.remove('hidden');$('#title').innerHTML=`Episode ${i} · ${current.length} 帧 · <span class="status ${current.status}">${statusText(current.status)}</span>`;$('#criteria').textContent=`任务：${meta.goal}；单步：${meta.step_done_criteria}；整体：${meta.task_done_criteria}`;$('#top').src=current.videos.top;$('#gel').src=current.videos.gelsight;bindPlayback();$('#top').onloadedmetadata=seek;$('#gel').onloadedmetadata=seek;renderList();seek()}
$('#frame').oninput=e=>{frame=+e.target.value;seek()};$('#prev').onclick=()=>{frame=Math.max(0,frame-1);seek()};$('#next').onclick=()=>{frame=Math.min(current.length-1,frame+1);seek()};document.querySelectorAll('[data-phase]').forEach(b=>b.onclick=()=>{let i=activeIndex();if(i>=0){segments[i].phase=b.dataset.phase;segments[i].confidence=null;segments[i].edited=true;render()}});$('#split').onclick=()=>{let i=activeIndex();if(i<0||frame===segments[i].start)return;let s=segments[i];segments.splice(i,1,{...s,end:frame},{...s,start:frame,phase:'release_continue',confidence:null,evidence:'',edited:true});selected=i+1;render()};$('#merge').onclick=()=>{let i=activeIndex();if(i>0){segments[i-1].end=segments[i].end;segments.splice(i,1);selected=i-1;render()}};
async function save(show=true){try{let r=await api(`/api/episodes/${current.episode}/save`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({segments})});segments=r.label.segments;current.status='pending';if(show){$('#msg').textContent=r.warnings&&r.warnings.length?'已保存（有提示）':'已保存';$('#msg').className=r.warnings&&r.warnings.length?'warn':'ok'}renderList();render();return true}catch(e){$('#msg').textContent='保存失败：'+e.message;$('#msg').className='warn';return false}}
$('#save').onclick=()=>save(true);$('#approve').onclick=async()=>{try{if(!(await save(false)))return;let r=await api(`/api/episodes/${current.episode}/review`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({status:'approved',reviewer:'local-web'})});current.status='approved';$('#msg').textContent='已批准';$('#msg').className='ok';renderList()}catch(e){$('#msg').textContent='批准失败：'+e.message;$('#msg').className='warn'}};$('#reject').onclick=async()=>{try{let r=await api(`/api/episodes/${current.episode}/review`,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({status:'rejected',reviewer:'local-web'})});current.status='rejected';$('#msg').textContent='已驳回';$('#msg').className='warn';renderList()}catch(e){$('#msg').textContent='驳回失败：'+e.message;$('#msg').className='warn'}};
window.onkeydown=e=>{if(!current||['INPUT','SELECT'].includes(document.activeElement.tagName))return;if(e.key==='ArrowLeft'){frame=Math.max(0,frame-1);seek()}else if(e.key==='ArrowRight'){frame=Math.min(current.length-1,frame+1);seek()}else if(e.key.toLowerCase()==='b')$('#split').click();else if(e.key==='Delete')$('#merge').click();else if(['1','2','3','4'].includes(e.key)){document.querySelector(`[data-phase]:nth-of-type(${e.key})`)?.click()}};
(async()=>{meta=await api('/api/meta');$('#goal').textContent=' · '+meta.goal;$('#lock').textContent=meta.locked?'已锁定（只读）':'';renderList()})();
</script></body></html>'''


def serve(root: Path, phases: Path, labels_dir: Path, host: str, port: int) -> None:
    ds = PhaseDataset(root)
    cfg = PhaseConfig(phases)
    labels = labels_root(labels_dir, cfg)
    lock_file = labels / "LOCKED.json"
    def lock_info():
        if not lock_file.exists(): return None
        try: return json.loads(lock_file.read_text(encoding="utf-8"))
        except Exception: return {"locked": True}

    class Handler(BaseHTTPRequestHandler):
        def _json(self, obj: Any, status: int = 200) -> None:
            data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)

        def _body(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n) or b"{}")

        def _label(self, i: int) -> dict[str, Any]:
            ep = ds.episodes[i]
            return _load_label_or_default(ds, cfg, labels, ep)

        def do_GET(self) -> None:
            u = urlparse(self.path)
            try:
                if u.path == "/":
                    b = HTML.encode("utf-8"); self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b); return
                if u.path == "/api/meta":
                    self._json({"goal": cfg.goal, "step_done_criteria": cfg.step_done_criteria, "task_done_criteria": cfg.task_done_criteria, "fps": ds.fps, "locked": lock_info() is not None, "lock_info": lock_info(), "phases": [p.__dict__ for p in cfg.phases], "episodes": self._episodes()}); return
                if u.path == "/api/episodes": self._json({"episodes": self._episodes()}); return
                if u.path.startswith("/api/episodes/"):
                    i = int(u.path.split("/")[3]); ep = ds.episodes[i]; label = self._label(i)
                    self._json({"episode": i, "length": ep.length, "fps": ds.fps, "video_from": ep.top_from, "video_to": ep.top_from + ep.length / ds.fps, "status": label.get("review", {}).get("status", "pending"), "locked": lock_info() is not None, "label": label, "videos": {"top": f"/video?episode={i}&camera=top", "gelsight": f"/video?episode={i}&camera=gelsight"}}); return
                if u.path == "/video":
                    q = parse_qs(u.query); i = int(q["episode"][0]); camera = q.get("camera", ["top"])[0]; key = "observation.images.gelsight" if camera == "gelsight" else "observation.images.top"; file = ds.video_path(ds.episodes[i], key); size = file.stat().st_size; self.send_response(200); self.send_header("Content-Type", mimetypes.guess_type(file.name)[0] or "video/mp4"); self.send_header("Content-Length", str(size)); self.send_header("Accept-Ranges", "bytes"); self.end_headers();
                    with file.open("rb") as f:
                        while chunk := f.read(1024 * 1024): self.wfile.write(chunk)
                    return
                self._json({"error": "not found"}, 404)
            except Exception as e: self._json({"error": str(e)}, 400)

        def _episodes(self) -> list[dict[str, Any]]:
            out = []
            for i, ep in sorted(ds.episodes.items()):
                label = self._label(i); out.append({"episode": i, "length": ep.length, "status": label.get("review", {}).get("status", "pending")})
            return out

        def do_POST(self) -> None:
            try:
                if lock_info() is not None:
                    self._json({"error": "批注已锁定，只能查看，不能修改"}, 423); return
                parts = urlparse(self.path).path.split("/"); i = int(parts[3]); ep = ds.episodes[i]; body = self._body(); path = labels / "labels" / f"episode_{i:06d}.json"; label = self._label(i)
                if self.path.endswith("/save"):
                    segments, errors = validate_segments(ds, cfg, ep, body.get("segments", []))
                    if errors: self._json({"error": "；".join(errors)}, 400); return
                    label["segments"] = segments; label["phases_sha256"] = cfg.sha256; label["edited"] = True; label["review"] = {"status": "pending", "reviewer": "", "reviewed_at": "", "comment": ""}; atomic_json(label, path); self._json({"ok": True, "label": label, "warnings": soft_warnings(ds, cfg, ep, label)}); return
                if self.path.endswith("/review"):
                    _, errors = validate_segments(ds, cfg, ep, label.get("segments", [])); status = body.get("status")
                    if errors: self._json({"error": "；".join(errors)}, 400); return
                    if status not in {"approved", "rejected", "pending"}: self._json({"error": "无效 status"}, 400); return
                    label["review"] = {"status": status, "reviewer": body.get("reviewer", "local-web"), "reviewed_at": datetime.now(timezone.utc).isoformat(), "comment": body.get("comment", "")}; atomic_json(label, path); self._json({"ok": True}); return
                self._json({"error": "not found"}, 404)
            except Exception as e: self._json({"error": str(e)}, 400)

        def log_message(self, *_args: Any) -> None: pass

    server = ThreadingHTTPServer((host, port), Handler)
    print(f"本机人工审阅已启动: http://{host}:{port}", flush=True)
    server.serve_forever()
