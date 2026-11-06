"""Live training dashboard: parses the training logs and plots them.

Reads whatever csm_train.py has written so far, so it works for runs already
in flight and needs no change to the training code. Curves are drawn
server-side as SVG and the page refreshes itself, so there is nothing to
install and it works over the same remote route as the approval tool.
"""
from __future__ import annotations

import argparse, glob, os, re, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

EP = re.compile(r"^\s*ep\s+(\d+)\s+train\s+([\d.]+)\s+val\s+([\d.]+) m\s+"
                r"fg IoU\s+([\d.]+)\s+region acc\s+([\d.]+)", re.M)
BEST = re.compile(r"best held-out error ([\d.]+) m vs baseline ([\d.]+) m")
SPLIT = re.compile(r"train (\d+) / test (\d+)")


def read_logs(d):
    runs = []
    for f in sorted(glob.glob(os.path.join(d, "*.log"))):
        txt = open(f, errors="ignore").read()
        pts = [(int(a), float(b), float(c), float(e), float(g))
               for a, b, c, e, g in EP.findall(txt)]
        if not pts:
            continue
        # a log may hold several sequential runs; split where epoch resets
        segs, cur = [], [pts[0]]
        for p in pts[1:]:
            if p[0] <= cur[-1][0]:
                segs.append(cur); cur = [p]
            else:
                cur.append(p)
        segs.append(cur)
        best = BEST.findall(txt)
        for i, sg in enumerate(segs):
            name = os.path.basename(f)[:-4] + (f"#{i+1}" if len(segs) > 1 else "")
            runs.append(dict(name=name, pts=sg,
                             best=(float(best[i][0]) if i < len(best) else None),
                             base=(float(best[i][1]) if i < len(best) else None),
                             live=(time.time() - os.path.getmtime(f) < 180)))
    return runs


def svg(runs, key, idx, title, ylab, lo=None, hi=None, w=760, h=260):
    xs = [p[0] for r in runs for p in r["pts"]] or [1]
    ys = [p[idx] for r in runs for p in r["pts"]] or [0]
    x1, y0, y1 = max(xs), (lo if lo is not None else min(ys)), (hi if hi is not None else max(ys))
    if y1 - y0 < 1e-9:
        y1 = y0 + 1
    pad = 46
    def X(v): return pad + (w - pad - 12) * v / max(x1, 1)
    def Y(v): return h - 26 - (h - 52) * (v - y0) / (y1 - y0)
    cols = ["#4f9cf9", "#f98c4f", "#5fd38d", "#d35f9c", "#b48cf9", "#f9d54f"]
    o = [f'<svg viewBox="0 0 {w} {h}" width="100%" style="background:#14161a">']
    o.append(f'<text x="{pad}" y="16" fill="#cfd6e4" font-size="13">{title}</text>')
    for t in range(5):
        v = y0 + (y1 - y0) * t / 4
        yy = Y(v)
        o.append(f'<line x1="{pad}" y1="{yy:.1f}" x2="{w-12}" y2="{yy:.1f}" stroke="#2a2f3a"/>')
        o.append(f'<text x="4" y="{yy+4:.1f}" fill="#7f8899" font-size="10">{v:.2f}</text>')
    for i, r in enumerate(runs):
        c = cols[i % len(cols)]
        d = " ".join(f'{"M" if k==0 else "L"}{X(p[0]):.1f},{Y(p[idx]):.1f}'
                     for k, p in enumerate(r["pts"]))
        o.append(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1.8"/>')
        last = r["pts"][-1]
        o.append(f'<circle cx="{X(last[0]):.1f}" cy="{Y(last[idx]):.1f}" r="3" fill="{c}"/>')
    o.append(f'<text x="{pad}" y="{h-8}" fill="#7f8899" font-size="10">epoch (max {x1})</text>')
    o.append(f'<text x="{w-12}" y="{h-8}" text-anchor="end" fill="#7f8899" '
             f'font-size="10">{ylab}</text></svg>')
    return "".join(o)


class H(BaseHTTPRequestHandler):
    logdir = "."
    def log_message(self, *a): pass
    def do_GET(self):
        u = urlparse(self.path)
        if u.path not in ("/", "/index.html"):
            self.send_response(404); self.end_headers(); return
        runs = read_logs(self.logdir)
        cols = ["#4f9cf9", "#f98c4f", "#5fd38d", "#d35f9c", "#b48cf9", "#f9d54f"]
        rows = []
        for i, r in enumerate(runs):
            last = r["pts"][-1]
            rows.append(
                f'<tr><td><span style="color:{cols[i%len(cols)]}">&#9632;</span> {r["name"]}</td>'
                f'<td>{last[0]}</td><td>{last[2]:.3f}</td><td>{last[3]:.3f}</td>'
                f'<td>{last[4]:.3f}</td>'
                f'<td>{"%.3f"%r["best"] if r["best"] else "&mdash;"}</td>'
                f'<td>{"running" if r["live"] else "done"}</td></tr>')
        body = f"""<!doctype html><meta charset=utf-8>
<meta http-equiv="refresh" content="15">
<title>CSM training</title>
<style>body{{background:#0f1115;color:#dde3ee;font:13px system-ui,sans-serif;margin:0;padding:14px}}
table{{border-collapse:collapse;margin:10px 0 18px;font-size:12.5px}}
td,th{{padding:4px 11px;border-bottom:1px solid #262b35;text-align:left}}
th{{color:#8b94a6;font-weight:600}} .g{{margin-bottom:14px}}</style>
<h2 style="margin:2px 0 10px;font-size:16px">canonical-surface training &mdash; {len(runs)} runs
<span style="color:#7f8899;font-size:12px">(auto-refresh 15s)</span></h2>
<table><tr><th>run</th><th>epoch</th><th>val (m)</th><th>fg IoU</th><th>region acc</th>
<th>best</th><th>state</th></tr>{''.join(rows)}</table>
<div class=g>{svg(runs,'val',2,'held-out canonical error (metres, lower is better)','m',lo=0.2)}</div>
<div class=g>{svg(runs,'fg',3,'foreground IoU (higher is better)','IoU',lo=0,hi=1)}</div>
<div class=g>{svg(runs,'acc',4,'region accuracy (higher is better)','acc',lo=0,hi=1)}</div>
"""
        b = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--host", default="127.0.0.1")
    a = ap.parse_args()
    H.logdir = a.logs
    print(f"training dashboard on http://{a.host}:{a.port}")
    ThreadingHTTPServer((a.host, a.port), H).serve_forever()


if __name__ == "__main__":
    main()
