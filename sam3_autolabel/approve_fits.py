"""Browser tool for approving mesh fits, one boat at a time.

The CNN that maps pixels to canonical boat coordinates can only be trained on
fits a human has confirmed, so this is the gate in front of it. Decisions are
written to disk on every keystroke, so the session is resumable and nothing is
lost if the browser or the server goes away.

    python3 approve_fits.py --rows <rows.pkl> --port 8077
    then open http://localhost:8077

Keys:  Y good (hull AND rig)   H hull only   I iffy   N reject   U undo   arrows

Tiers exist because "good or not" loses information: an iffy fit is still
usable supervision (down-weighted, or hull pixels only) where an outright
wrong one is not. --review lets a tier be revisited without touching the rest.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import pickle
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

LOCK = threading.Lock()
COL = {"hull": (255, 165, 0), "mainsail": (60, 140, 250), "jib": (235, 60, 180)}


def overlay_png(row, up: int = 5) -> str:
    """Crop beside fit, as a base64 PNG, upscaled so the rig is legible."""
    import fit_mesh_to_mask as FM
    import build_boat_mesh as BM
    img = cv2.cvtColor(row["b"]["img"], cv2.COLOR_BGR2RGB)
    big = cv2.resize(img, None, fx=up, fy=up, interpolation=cv2.INTER_LANCZOS4)
    ov = big.copy()
    for nm in ("hull", "mainsail", "jib"):
        m = cv2.resize(row["pr"][nm].astype(np.uint8), None, fx=up, fy=up,
                       interpolation=cv2.INTER_NEAREST).astype(bool)
        ov[m] = (0.30 * np.array(COL[nm]) + 0.70 * ov[m]).astype(np.uint8)
        e = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_GRADIENT,
                             np.ones((5, 5), np.uint8)).astype(bool)
        ov[e] = COL[nm]
    ig = cv2.resize(row["ig"].astype(np.uint8), None, fx=up, fy=up,
                    interpolation=cv2.INTER_NEAREST).astype(bool)
    ov[ig] = (0.45 * np.array([120, 120, 120]) + 0.55 * ov[ig]).astype(np.uint8)
    # stern -> bow arrow, drawn from the fitted pose itself
    V, F, G, K, AX = BM.build()
    ux, vy = FM.project_points(row["p"], [K["stern"], K["bow"]])
    cv2.arrowedLine(ov, (int(ux[0] * up), int(vy[0] * up)),
                    (int(ux[1] * up), int(vy[1] * up)), (0, 230, 118),
                    max(2, up // 2), tipLength=0.12)
    pair = np.hstack([big, np.full((big.shape[0], 8, 3), 255, np.uint8), ov])
    ok, buf = cv2.imencode(".png", cv2.cvtColor(pair, cv2.COLOR_RGB2BGR))
    return base64.b64encode(buf.tobytes()).decode()


PAGE = """<!doctype html><meta charset=utf-8><title>Fit approval</title>
<style>
 body{background:#14161a;color:#e8e8e8;font:14px system-ui,sans-serif;margin:0;
      display:flex;flex-direction:column;height:100vh}
 header{padding:10px 16px;background:#1d2026;display:flex;gap:18px;align-items:center;
        flex-wrap:wrap}
 #img{flex:1;display:flex;align-items:center;justify-content:center;overflow:auto;padding:8px}
 img{max-width:100%;max-height:100%;image-rendering:auto}
 .k{display:inline-block;padding:2px 7px;border:1px solid #555;border-radius:4px;
    background:#272b33;margin-right:4px;font-family:ui-monospace,monospace}
 .tag{padding:2px 10px;border-radius:10px;font-weight:600}
 .good{background:#1b5e20}.hull{background:#5d4037}.iffy{background:#6b5e16}
 .rej{background:#7f1d1d}.none{background:#333}
 b{color:#90caf9}
</style>
<header>
  <div><b id=pos></b> &nbsp; <span id=name></span></div>
  <div id=stat></div>
  <div><span class=tag id=dec>—</span></div>
  <div style="margin-left:auto">
    <span class=k>Y</span>good <span class=k>H</span>hull only
    <span class=k>I</span>iffy <span class=k>N</span>reject <span class=k>U</span>undo
    <span class=k>&larr;&rarr;</span>move
  </div>
  <div id=tally></div>
</header>
<div id=img><img id=shot></div>
<script>
let i=0, N=0, meta=[], dec={};
const T={good:'good',hull:'hull',iffy:'iffy',reject:'rej'};
async function boot(){
  const r=await fetch('/meta'); const j=await r.json();
  meta=j.meta; N=meta.length; dec=j.dec; i=j.start|0; show();
}
function tally(){
  let g=0,h=0,f=0,n=0;
  for(const m of meta){ const d=dec[m.key];
    if(d==='good')g++; else if(d==='hull')h++; else if(d==='iffy')f++; else if(d==='reject')n++; }
  document.getElementById('tally').textContent=
    `good ${g} · hull ${h} · iffy ${f} · reject ${n} · left ${N-g-h-f-n}`;
}
async function show(){
  const m=meta[i];
  document.getElementById('pos').textContent=`${i+1}/${N}`;
  document.getElementById('name').textContent=
    `${m.name}   IoU ${m.iou}  hull ${m.hull}  sail ${m.sail}   yaw ${m.yaw}°  heel ${m.heel}°`;
  const d=dec[m.key]||null;
  const e=document.getElementById('dec');
  e.className='tag '+(d?T[d]:'none'); e.textContent=d?d:'—';
  tally();
  const r=await fetch('/img?i='+i); const j=await r.json();
  document.getElementById('shot').src='data:image/png;base64,'+j.png;
}
async function set(v){
  const m=meta[i]; dec[m.key]=v;
  await fetch('/set?i='+i+'&v='+v);
  if(i<N-1){i++;} show();
}
document.addEventListener('keydown',async e=>{
  const k=e.key.toLowerCase();
  if(k==='y')      set('good');
  else if(k==='h') set('hull');
  else if(k==='i') set('iffy');
  else if(k==='n') set('reject');
  else if(k==='u'){ const m=meta[i]; delete dec[m.key];
                    await fetch('/set?i='+i+'&v=none'); show(); }
  else if(e.key==='ArrowRight'){ if(i<N-1){i++; show();} }
  else if(e.key==='ArrowLeft'){ if(i>0){i--; show();} }
});
boot();
</script>"""


class Handler(BaseHTTPRequestHandler):
    token: str = ""
    rows: list = []
    meta: list = []
    out: Path = Path("fit_approvals.json")
    dec: dict = {}

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _cookie_token(self):
        raw = self.headers.get("Cookie", "") or ""
        for part in raw.split(";"):
            k, _, v = part.strip().partition("=")
            if k == "t":
                return v
        return ""

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        u = urlparse(self.path)
        qs = parse_qs(u.query)
        if self.token:
            # Token in the query string, or in a cookie the page sets once,
            # so a reload or a keystroke does not need it re-typed.
            given = (qs.get("t", [""])[0]
                     or self._cookie_token())
            if given != self.token:
                self._send(403, b"forbidden", "text/plain")
                return
            if qs.get("t", [""])[0] == self.token and u.path == "/":
                self.send_response(200)
                self.send_header("Set-Cookie",
                                 f"t={self.token}; Path=/; Max-Age=86400; SameSite=Lax")
                body = PAGE.encode()
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
        if u.path == "/":
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif u.path == "/meta":
            # In review mode every item already has a decision, so start at
            # the top rather than hunting for an undecided one.
            start = next((n for n, m in enumerate(self.meta)
                          if m["key"] not in self.dec), 0)
            self._json({"meta": self.meta, "dec": self.dec, "start": start})
        elif u.path == "/img":
            i = int(qs.get("i", ["0"])[0])
            self._json({"png": overlay_png(self.rows[i])})
        elif u.path == "/set":
            i = int(qs.get("i", ["0"])[0])
            v = qs.get("v", ["none"])[0]
            key = self.meta[i]["key"]
            with LOCK:
                if v == "none":
                    self.dec.pop(key, None)
                else:
                    self.dec[key] = v
                # Written on EVERY keystroke: a long approval session should
                # never be lost to a crash or a closed tab.
                self.out.write_text(json.dumps(self.dec, indent=1, sort_keys=True))
            self._json({"ok": True})
        else:
            self._json({"error": "not found"}, 404)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", default="fit_approvals.json")
    ap.add_argument("--review", default="",
                    help="only show fits whose current decision is in this "
                         "comma list (e.g. 'reject'); others are left alone")
    ap.add_argument("--port", type=int, default=8077)
    ap.add_argument("--host", default="127.0.0.1",
                    help="0.0.0.0 to accept connections from elsewhere. Only "
                         "do that with --token set: this tool writes labels "
                         "to disk and has no other access control.")
    ap.add_argument("--token", default="",
                    help="shared secret required on every request; generated "
                         "automatically when binding beyond localhost")
    a = ap.parse_args()

    rows = pickle.load(open(a.rows, "rb"))
    rows.sort(key=lambda r: -r["sc"])          # best first, so good ones come early
    prev = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    if a.review:
        want = {t.strip() for t in a.review.split(",") if t.strip()}
        rows = [r for r in rows
                if prev.get(f"f{r['b']['frame']:02d}_obj{r['b']['obj']}") in want]
    meta = []
    for r in rows:
        p = r["p"]
        # Key MUST include the window. In harvested data `frame` is a
        # window-LOCAL index (1-4) and object ids restart per window, so
        # f02_obj3 named 13 different boats and decisions overwrote one
        # another: 339 judgements collapsed onto 103 keys.
        w = r["b"].get("win")
        meta.append(dict(
            key=(f"w{w:05d}_f{r['b']['frame']:02d}_obj{r['b']['obj']}" if w is not None
                 else f"f{r['b']['frame']:02d}_obj{r['b']['obj']}"),
            name=f"frame {r['b']['frame']:02d}  object {r['b']['obj']}",
            iou=round(float(r["a"]), 2), hull=round(float(r["h"]), 2),
            sail=round(float(r["s"]), 2),
            yaw=int(np.degrees(p[0]) % 360), heel=int(np.degrees(p[2]))))
    if a.host not in ("127.0.0.1", "localhost") and not a.token:
        import secrets
        a.token = secrets.token_urlsafe(16)
        print(f"!! binding to {a.host}; generated access token")
    Handler.token = a.token
    Handler.rows, Handler.meta = rows, meta
    Handler.out = Path(a.out)
    Handler.dec = json.loads(Handler.out.read_text()) if Handler.out.exists() else {}
    print(f"{len(rows)} fits loaded, {len(Handler.dec)} already decided")
    suffix = f"/?t={a.token}" if a.token else ""
    print(f"open http://{a.host}:{a.port}{suffix}   (decisions -> {a.out})")
    if a.token:
        print(f"token: {a.token}")
    ThreadingHTTPServer((a.host, a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
