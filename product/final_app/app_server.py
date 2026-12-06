"""app_server.py: web app for the AI-UGC system. Started from the notebook so it can call analyze_video()."""
import importlib, json, os, sys, time, uuid, threading
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware

HERE = Path(__file__).resolve().parent
def _js(o): return o.item() if hasattr(o, "item") else str(o)
def _json(obj, code=200): return Response(json.dumps(obj, default=_js), status_code=code, media_type="application/json")

class Cancelled(Exception):
    pass

def _info(path, rid):
    """Duration and face-visible % for the page header (best effort)."""
    info = {}
    try:
        import cv2, numpy as np
        cap = cv2.VideoCapture(str(path)); fps, n = cap.get(cv2.CAP_PROP_FPS) or 0, cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0; cap.release()
        if fps > 0 and n > 0: info["duration_s"] = round(n / fps, 1)
        if fps > 0: info["fps"] = round(float(fps), 2)
        H = sys.modules.get("ugc_extract_hook")
        f = H.OUT_ROOT / Path(path).stem / "landmarks_first25.npz" if H else None
        if f is not None and f.exists():
            info["face_visible_pct"] = round(100 * float(np.isfinite(np.load(f)["face"][:, 0, 0].astype("float32")).mean()))
    except Exception:
        pass
    return info

def create_app(analyze_video, render_report=None, data_dir=None):
    if data_dir is None:
        data_dir = Path(os.environ.get("UGC_BASE", r"D:\UGC_Project")) / "app_data"      # same base folder as the rest of the project
    data = Path(data_dir); (data / "uploads").mkdir(parents=True, exist_ok=True); (data / "history").mkdir(exist_ok=True)
    lock, jobs, app = threading.Lock(), {}, FastAPI(title="AI-UGC Realism Detection")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    for p_ in (str(Path(data_dir).parent),):
        if p_ not in sys.path: sys.path.insert(0, p_)

    @app.get("/")
    def index():
        return HTMLResponse((HERE / "index.html").read_text(encoding="utf-8"))

    def run(rid, path, prompt, name):
        j = jobs[rid]
        def cb(pct, msg):
            if j["cancel"]: raise Cancelled()
            j["pct"], j["msg"] = pct, msg
        H = None
        try:
            j["msg"] = "Waiting for the previous analysis to finish"
            with lock:                                   # one analysis at a time (shared models)
                if j["cancel"]: raise Cancelled()
                j["pct"], j["msg"] = 11, "Starting"
                try: H = importlib.import_module("ugc_extract_hook")
                except Exception: H = None
                if H is not None: H.progress_cb = cb
                try: rep = analyze_video(str(path), prompt_text=prompt or None)
                finally:
                    if H is not None: H.progress_cb = None
            if j["cancel"]: raise Cancelled()
            rep["clip"], rep["id"], rep["created"] = name or path.name, rid, time.strftime("%Y-%m-%d %H:%M")
            rep["prompt_given"], rep["info"] = bool(prompt), _info(path, rid)
            if render_report:
                try: rep["report_text"] = render_report(rep)
                except Exception: pass
            (data / "history" / (rid + ".json")).write_text(json.dumps(rep, default=_js), encoding="utf-8")
            j.update(pct=100, msg="Done", report=rep, done=True)
        except Cancelled:
            j.update(error="Stopped", stopped=True, done=True)
        except ValueError as e:                          # e.g. video too short
            j.update(error=str(e), done=True)
        except Exception as e:
            j.update(error="analysis failed: " + str(e)[:200], done=True)

    @app.post("/api/analyze")
    def analyze(video: UploadFile = File(...), prompt: str = Form("")):
        rid = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
        path = data / "uploads" / (rid + (Path(video.filename or "").suffix.lower() or ".mp4"))
        path.write_bytes(video.file.read())
        jobs[rid] = dict(pct=10, msg="Uploaded", done=False, error=None, stopped=False, report=None, cancel=False)
        threading.Thread(target=run, args=(rid, path, prompt.strip(), video.filename), daemon=True).start()
        return _json({"job": rid})

    @app.get("/api/status/{job}")
    def status(job: str):
        j = jobs.get(job)
        if not j: return _json({"error": "unknown job"}, 404)
        out = {k: j[k] for k in ("pct", "msg", "done", "error", "stopped")}
        if j["report"] is not None: out["report"] = j["report"]
        return _json(out)

    @app.post("/api/cancel/{job}")
    def cancel(job: str):
        if job in jobs: jobs[job]["cancel"] = True
        return _json({"ok": True})

    @app.get("/api/video/{rid}")
    def video(rid: str):
        files = sorted((data / "uploads").glob(Path(rid).name + ".*"))
        return FileResponse(str(files[0])) if files else _json({"error": "not found"}, 404)

    @app.get("/api/history")
    def history():
        rows = []
        for f in sorted((data / "history").glob("*.json"), reverse=True)[:50]:
            r = json.loads(f.read_text(encoding="utf-8"))
            rows.append({k: r.get(k) for k in ("id", "clip", "created", "verdict", "realism_score")})
        return _json(rows)

    @app.get("/api/report/{rid}")
    def report(rid: str):
        f = data / "history" / (Path(rid).name + ".json")
        return _json(json.loads(f.read_text(encoding="utf-8"))) if f.exists() else _json({"error": "not found"}, 404)

    return app
