"""Small fixed-command web dashboard for the DexCanvas MuJoCo workspace."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = str(ROOT / ".venv/bin/python")
LIB = str(ROOT / ".venv/lib/python3.11/site-packages/mujoco")
SCENE = "assets/robots/rby1/mujoco/rby1_dg5f_s_dexcanvas.xml"
TRAJ = "data/dexcanvas_v01/processed/dexcanvas/mano/right/s02__cube1__09__003/0/trajectory_keypoints.npz"
LOG_DIR = ROOT / "runs/mujoco_stage_web"
TASKS = {
    "stage1": ("실제 DexCanvas retarget", [[PY, "-m", "dexengine.data.read_raw.hoi", "--robot-type", "dg5f_s", "--dataset-root", "data/dexcanvas_v01", "--datasets", "dexcanvas", "--task", "dexcanvas:s02__cube1__09__003", "--min-free-gb", "1"]]),
    "stage2": ("MuJoCo scene 생성 + 움직임 기록 smoke · placement/arm IK 미구현", [[PY, "scripts/build_mujoco_rby1_dg5f.py"], [PY, "scripts/build_dexcanvas_mjcf.py"], [PY, "scripts/stage2_mujoco.py", "--scene", SCENE, "--steps", "1000", "--demo-motion", "--out", "runs/mujoco_stage_web/stage2_demo_rollout.npz"]]),
    "stage4": ("MuJoCo rollout 저장/재로드 smoke · train-ready export 미구현", [[PY, "scripts/stage3_4_mujoco_smoke.py", "--scene", SCENE, "--steps", "32", "--out", "runs/mujoco_stage_web/stage4_smoke.npz"]]),
}
VIEWERS = {
    "stage1_view": ("8001", [PY, "scripts/view_stage1_mjviser.py", "--port", "8001"]),
    "stage2_view": ("8002", [PY, "scripts/view_stage1_mjviser.py", "--scene", SCENE, "--trajectory", "runs/mujoco_stage_web/stage2_grounded.npz", "--title", "Stage 2 grounded IK (collision checked)", "--fps", "50", "--port", "8002"]),
}
state = {name: {"status": "idle", "exit_code": None, "log": "", "started": None} for name in (*TASKS, *VIEWERS)}
lock = threading.Lock()


def start(name: str) -> tuple[bool, str]:
    if name not in state:
        return False, "unknown task"
    with lock:
        if state[name]["status"] == "running":
            return False, "already running"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"{name}.log"
        state[name] = {"status": "running", "exit_code": None, "log": str(log_path), "started": datetime.now().isoformat(timespec="seconds")}

    def run() -> None:
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = LIB + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        env["PYTHONUNBUFFERED"] = "1"
        commands = TASKS[name][1] if name in TASKS else [VIEWERS[name][1]]
        code = 0
        with log_path.open("w") as log:
            for command in commands:
                log.write("$ " + " ".join(command) + "\n")
                log.flush()
                process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=False)
                code = process.returncode
                if code:
                    break
        with lock:
            state[name]["status"] = "done" if code == 0 else "failed"
            state[name]["exit_code"] = code

    threading.Thread(target=run, daemon=True).start()
    return True, "started"


PAGE = """<!doctype html><meta charset='utf-8'><title>DexCanvas MuJoCo stages</title>
<style>body{font:16px system-ui;margin:2rem auto;max-width:1050px;background:#111827;color:#f3f4f6}button,a{font:inherit;padding:.5rem .8rem;margin:.3rem;background:#2563eb;color:white;border:0;border-radius:6px;cursor:pointer}a{text-decoration:none}article{padding:1rem;margin:1rem 0;background:#1f2937;border-radius:8px}small{color:#cbd5e1}pre{background:#030712;padding:1rem;white-space:pre-wrap;max-height:360px;overflow:auto}iframe{width:100%;height:620px;border:0;background:white}</style>
<h1>DexCanvas → MuJoCo</h1><p>Task: s02__cube1__09__003 · DG5F-S · RB-Y1</p><div id='tasks'></div>
<p>Stage 3 원본 학습: ADOPTED tree와 Isaac Lab 실행 환경을 준비 중입니다. <a href="http://" id="tb" target="_blank">TensorBoard (6006)</a></p>
<h2>Viewer</h2><button onclick="run('stage1_view')">Stage 1 viewer 시작</button><button onclick="run('stage2_view')">Stage 2 viewer 시작</button>
<a id='open' target='_blank'>새 탭에서 열기</a><select id='which' onchange='showViewer()'><option value='8001'>Stage 1 손 retarget</option><option value='8002' selected>Stage 2 grounded IK</option></select><iframe id='viewer'></iframe>
<script>document.getElementById('tb').href='http://'+location.hostname+':6006';const spec={stage1:'실제 DexCanvas retarget',stage2:'Scene 생성 + 동작 기록 smoke (배치/arm IK 미구현)',stage4:'Rollout 저장 smoke (train-ready export 미구현)'};
async function run(id){let r=await fetch('/api/run/'+id,{method:'POST'});let j=await r.json();if(!r.ok)alert(j.message);refresh()}
function showViewer(){let port=document.getElementById('which').value,host=location.hostname,url='http://'+host+':'+port;document.getElementById('viewer').src=url;document.getElementById('open').href=url}
async function refresh(){let s=await (await fetch('/api/status')).json();document.getElementById('tasks').innerHTML=Object.entries(spec).map(([id,label])=>`<article><button onclick="run('${id}')">${id.toUpperCase()} 실행</button> ${label}<br><small>상태: ${s[id].status} · 시작: ${s[id].started||'-'} · exit: ${s[id].exit_code??'-'}</small><pre id='log-${id}'></pre></article>`).join('');for(let id of Object.keys(spec)){let v=await(await fetch('/api/log/'+id)).text();document.getElementById('log-'+id).textContent=v}}showViewer();refresh();setInterval(refresh,3000)</script>"""


class Handler(BaseHTTPRequestHandler):
    def respond(self, code: int, content: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_GET(self) -> None:
        if self.path == "/":
            self.respond(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path == "/api/status":
            with lock:
                content = json.dumps(state).encode()
            self.respond(200, content, "application/json")
        elif self.path.startswith("/api/log/") and self.path.split("/")[-1] in state:
            name = self.path.split("/")[-1]
            path = LOG_DIR / f"{name}.log"
            content = path.read_bytes()[-12000:] if path.exists() else b""
            self.respond(200, content, "text/plain; charset=utf-8")
        else:
            self.respond(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if not self.path.startswith("/api/run/"):
            self.respond(404, b"not found", "text/plain")
            return
        ok, message = start(self.path.split("/")[-1])
        self.respond(200 if ok else 409, json.dumps({"message": message}).encode(), "application/json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8010)
    parser.add_argument("--start-stage2", action="store_true")
    args = parser.parse_args()
    if args.start_stage2:
        start("stage2")
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    print(f"[stage-web] http://0.0.0.0:{args.port}", flush=True)
    server.serve_forever()
