"""Click-to-trace a real mainsail, and read the class widths straight off it.

The mesh's sail planform is currently a guess between the class cross-widths
and a plain triangle. This lets a human mark the actual outline on a
broadside frame; the tool then converts the clicks into the SAME quantities
sail_geometry.MAIN is written in -- foot, quarter, half, three-quarter and
upper widths as a fraction of the luff -- so the trace drops straight in.

Scale is self-calibrating: the mast step and masthead are clicked too, and
the known 5.300 m between them sets metres per pixel. Nothing depends on the
pose the solver happened to choose.
"""
from __future__ import annotations

import argparse, base64, json, os, secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np

MAST_M = 5.300          # mast step -> masthead, from the template

LAYERS = [
    ("step",    "mast step (deck)", 1),
    ("head",    "masthead",         1),
    ("outline", "MAINSAIL perimeter", 0),
    ("jib",     "JIB perimeter", 0),
    ("jibtack", "jib tack (front bottom corner)", 1),
    ("hull",    "HULL perimeter", 0),
]

PAGE = """<!doctype html><meta charset=utf-8><title>trace the mainsail</title>
<style>
body{background:#111;color:#ddd;font:13px system-ui,sans-serif;margin:0;display:flex}
#side{width:290px;padding:12px;flex:0 0 290px;overflow:auto;height:100vh;box-sizing:border-box}
#wrap{flex:1;overflow:auto;height:100vh}
canvas{display:block;cursor:crosshair}
.l{padding:6px 8px;margin:3px 0;border-radius:5px;background:#1d2029;cursor:pointer}
.l.on{background:#2f6fd0;color:#fff}
.k{color:#8b94a6}
table{border-collapse:collapse;font-size:12px;width:100%;margin-top:8px}
td{padding:2px 4px;border-bottom:1px solid #262b35}
button{background:#2a2f3a;color:#ddd;border:0;padding:6px 10px;border-radius:5px;cursor:pointer;margin:2px}
</style>
<div id=side>
<h3 style="margin:2px 0 8px">trace the mainsail</h3>
<div class=k>Click the mast step and masthead (that sets the scale), then
click all the way round the mainsail's perimeter -- 15-25 points, most of
them on the leech. Later clicks are inserted into the nearest edge, so you can
go round once roughly and then add detail anywhere. The corners are worked out
from the outline. Keys 1-6 pick a layer, <b>z</b> undoes, <b>c</b> clears the
layer. Everything saves as you click.</div>
<div id=layers></div>
<button onclick="undo()">undo (z)</button><button onclick="clr()">clear layer (c)</button>
<div id=out></div>
<div id=res class=k style="margin-top:10px"></div>
</div>
<div id=wrap><canvas id=cv></canvas></div>
<script>
const LAYERS=__LAYERS__, TOK=__TOK__;
let cur=0, pts=__PTS__, img=new Image();
img.onload=()=>{const c=document.getElementById('cv');c.width=img.width;c.height=img.height;draw();};
img.src="img?t="+TOK;
function draw(){
 const c=document.getElementById('cv'),x=c.getContext('2d');
 x.drawImage(img,0,0);
 const cols=['#ff5252','#ffb142','#4fd38d','#4f9cf9','#d35fd3','#ffffff'];
 LAYERS.forEach((L,i)=>{
  const P=pts[L[0]]||[];
  x.strokeStyle=cols[i];x.fillStyle=cols[i];x.lineWidth=2;
  if(L[2]===0&&P.length>1){x.beginPath();x.moveTo(P[0][0],P[0][1]);
   for(let k=1;k<P.length;k++)x.lineTo(P[k][0],P[k][1]);
   if(P.length>2)x.closePath();x.stroke();}
  P.forEach(p=>{x.beginPath();x.arc(p[0],p[1],4,0,7);x.fill();
   x.strokeStyle='#000';x.lineWidth=1;x.stroke();x.strokeStyle=cols[i];});
 });
 render();
}
function render(){
 document.getElementById('layers').innerHTML=LAYERS.map((L,i)=>
  `<div class="l ${i==cur?'on':''}" onclick="cur=${i};draw()">${i+1}. ${L[1]}
   <span class=k>(${(pts[L[0]]||[]).length})</span></div>`).join('');
}
document.getElementById('cv').addEventListener('click',e=>{
 const r=e.target.getBoundingClientRect();
 const p=[Math.round(e.clientX-r.left),Math.round(e.clientY-r.top)];
 const k=LAYERS[cur][0], lim=LAYERS[cur][2];
 pts[k]=pts[k]||[];
 if(lim===1){pts[k]=[p];}
 else if(pts[k].length<3){pts[k].push(p);}
 else{
  // Insert into the nearest EDGE of the closed loop, not at the end:
  // appending a refinement point to a finished outline makes the polygon
  // zigzag back on itself and corrupts the width profile.
  let best=0,bd=1e18,P=pts[k];
  for(let i=0;i<P.length;i++){
   const a=P[i],b=P[(i+1)%P.length];
   const vx=b[0]-a[0],vy=b[1]-a[1],L=vx*vx+vy*vy;
   let t=L>0?((p[0]-a[0])*vx+(p[1]-a[1])*vy)/L:0; t=Math.max(0,Math.min(1,t));
   const dx=a[0]+t*vx-p[0],dy=a[1]+t*vy-p[1],d=dx*dx+dy*dy;
   if(d<bd){bd=d;best=i;}
  }
  P.splice(best+1,0,p);
 }
 save();draw();
});
function undo(){const k=LAYERS[cur][0];if(pts[k]&&pts[k].length)pts[k].pop();save();draw();}
function clr(){pts[LAYERS[cur][0]]=[];save();draw();}
document.addEventListener('keydown',e=>{
 if(e.key>='1'&&e.key<='6'){cur=+e.key-1;draw();}
 if(e.key==='z')undo(); if(e.key==='c')clr();
});
function save(){
 fetch('save?t='+TOK,{method:'POST',body:JSON.stringify(pts)})
  .then(r=>r.json()).then(j=>{document.getElementById('res').innerHTML=j.html||'';});
}
</script>
"""


def _sail_profile(out, step, mast, tack_hint=None):
    """(luff length, height fractions, widths, foot length, corner indices).

    tack_hint pins the tack when the geometry cannot settle it: on the jib
    both bottom corners are far from the mast, so "nearest the mast line" --
    which is right for a main -- picks the clew instead.
    """
    u = (mast - step) / max(np.linalg.norm(mast - step), 1e-9)
    h = out @ u
    i_head = int(np.argmax(h))
    dm = np.abs(np.cross(np.repeat(u[None], len(out), 0), out - step))
    low = h <= np.quantile(h, 0.45)
    if not low.any():
        low = np.ones(len(out), bool)
    cand = np.where(low)[0]
    if tack_hint is not None:
        i_tack = int(np.argmin(np.linalg.norm(out - tack_hint, axis=1)))
    else:
        i_tack = int(cand[np.argmin(dm[cand])])
    tack, head = out[i_tack], out[i_head]
    L = float(np.linalg.norm(head - tack))
    if L < 1e-6:
        return None
    ul = (head - tack) / L
    q = out - tack
    perp = np.cross(np.repeat(ul[None], len(q), 0), q)
    pool = cand if tack_hint is None else np.arange(len(out))
    i_clew = int(pool[np.argmax(np.abs(perp)[pool])])
    n = len(out)
    a, b = sorted((i_tack, i_head))
    arc1 = list(range(a, b + 1))
    arc2 = list(range(b, n)) + list(range(0, a + 1))
    arc = arc1 if i_clew in arc1 else arc2
    f = (q[arc] @ ul) / L
    w = np.abs(perp[arc])
    o = np.argsort(f)
    return L, f[o], w[o], float(np.linalg.norm(out[i_clew] - tack)), i_tack, i_clew


def _poly_area(P):
    return 0.5 * abs(float(np.sum(P[:, 0] * np.roll(P[:, 1], -1)
                                  - np.roll(P[:, 0], -1) * P[:, 1])))


def _hull_report(out, mpp):
    """Length and freeboard profile from a traced hull outline."""
    c = out - out.mean(0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    ax = vt[0]                                   # the long axis of the hull
    up = np.array([-ax[1], ax[0]])
    t = c @ ax
    hgt = c @ up
    if np.mean(hgt[np.argsort(t)[:3]]) > 0:      # keep "up" pointing up (-y)
        up, hgt = -up, -hgt
    L = float(t.max() - t.min()) * mpp
    rows = [f"length (bow&rarr;stern): <b>{L:.3f} m</b> "
            f"<span class=k>(class 420 hull 4.20 m)</span>",
            f"deepest-to-highest: <b>{(hgt.max()-hgt.min())*mpp*1000:.0f} mm</b>"]
    tn = (t - t.min()) / max(t.max() - t.min(), 1e-9)
    o = np.argsort(tn)
    rows.append("<table><tr><td>along hull</td><td>height</td></tr>" + "".join(
        f"<tr><td>{f*100:.0f}%</td><td><b>"
        f"{(np.interp(f, tn[o], hgt[o]) - hgt.min())*mpp*1000:.0f} mm</b></td></tr>"
        for f in (0.05, 0.5, 0.95)) + "</table>")
    rows.append(f"<span class=k>heights are above the outline's lowest point, "
                f"so they read as freeboard only if you traced the waterline</span>")
    return rows


def measure(pts):
    """Turn a clicked perimeter into the quantities sail_geometry.MAIN uses.

    Only the mast step and masthead are named by the user; the sail's corners
    are read OFF the outline. Along the mast direction the outline's extremes
    are the tack and the head, and the point furthest from the line joining
    them is the clew. The perimeter then splits into two arcs -- the luff,
    which hugs that line, and the leech-plus-foot, which does not -- so the
    width profile comes from whichever arc carries the clew.
    """
    def one(k):
        v = pts.get(k) or []
        return np.array(v[0], float) if v else None

    step, mast = one("step"), one("head")
    if step is None or mast is None:
        return "<i>click the mast step and masthead to set the scale</i>"
    mpp = MAST_M / max(float(np.linalg.norm(mast - step)), 1e-9)
    rows = [f"scale: <b>{mpp*100:.3f} cm per pixel</b>"]

    for key, label, hint in (("outline", "MAINSAIL", None),
                             ("jib", "JIB", "jibtack")):
        out = np.array(pts.get(key) or [], float)
        if len(out) < 4:
            continue
        res = _sail_profile(out, step, mast,
                            one(hint) if hint else None)
        if res is None:
            continue
        L, f, w, foot, _, i_c = res
        Lm = L * mpp
        rows.append(f"<br><b>{label}</b>")
        rows.append(f"luff: <b>{Lm:.3f} m</b>")
        rows.append(f"foot (tack&rarr;clew): <b>{foot*mpp*1000:.0f} mm</b>")
        rows.append(f"clew at <b>{f[np.argmax(w)]*100:.0f}%</b> of the luff")
        want = [("quarter", 0.25), ("half", 0.50), ("three_quarter", 0.75),
                ("upper", 1 - 0.6 / max(Lm, 1e-9))]
        rows.append("<table>" + "".join(
            f"<tr><td>{nm}</td><td>{fr*100:.0f}%</td>"
            f"<td><b>{np.interp(fr, f, w)*mpp*1000:.0f} mm</b></td></tr>"
            for nm, fr in want) + "</table>")
        rows.append(f"area <b>{_poly_area(out)*mpp*mpp:.2f} m&sup2;</b> "
                    f"<span class=k>({len(out)} pts)</span>")

    hull = np.array(pts.get("hull") or [], float)
    if len(hull) >= 4:
        rows.append("<br><b>HULL</b>")
        rows += _hull_report(hull, mpp)
        rows.append(f"<span class=k>{len(hull)} pts</span>")
    return "<br>".join(rows)


class H(BaseHTTPRequestHandler):
    img_b64 = ""
    store = "trace_points.json"
    token = ""

    def log_message(self, *a):
        pass

    def _auth(self):
        q = parse_qs(urlparse(self.path).query)
        if self.token and q.get("t", [""])[0] != self.token:
            self.send_response(403); self.end_headers()
            self.wfile.write(b"forbidden"); return False
        return True

    def do_GET(self):
        if not self._auth():
            return
        p = urlparse(self.path).path
        if p == "/img":
            raw = base64.b64decode(H.img_b64)
            self.send_response(200)
            self.send_header("Content-Type", "image/png")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers(); self.wfile.write(raw); return
        pts = {}
        if os.path.exists(H.store):
            pts = json.load(open(H.store))
        body = (PAGE.replace("__LAYERS__", json.dumps(LAYERS))
                    .replace("__TOK__", json.dumps(H.token))
                    .replace("__PTS__", json.dumps(pts))).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def do_POST(self):
        if not self._auth():
            return
        n = int(self.headers.get("Content-Length", 0))
        pts = json.loads(self.rfile.read(n) or b"{}")
        json.dump(pts, open(H.store, "w"), indent=1)
        out = json.dumps({"html": measure(pts)}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers(); self.wfile.write(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", default="trace_points.json")
    ap.add_argument("--port", type=int, default=8081)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--token", default="")
    a = ap.parse_args()
    H.img_b64 = base64.b64encode(open(a.image, "rb").read()).decode()
    H.store = a.out
    H.token = a.token or secrets.token_urlsafe(9)
    print(f"http://{a.host}:{a.port}/?t={H.token}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
