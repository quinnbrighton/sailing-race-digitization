"""Human heading labelling with active selection (127.0.0.1 only). Batches of 12 crops with the model's predicted bow
direction; the user confirms it or drags stern -> bow. Each batch is scored against the predictions made BEFORE it was
labelled (the honest 'more right than wrong' number). Retrain = approved fits + user labels -> heading_probe_user.pt.
usage: heading_label_app.py [port]"""
import sys, os, json, time, threading, base64, pickle, numpy as np, cv2, torch, torch.nn.functional as F
from flask import Flask, jsonify, request
PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 8765; sys.argv = sys.argv[:1]
src = open("heading_probe.py").read(); exec(compile(src[:src.index("hd = Head().to(dev); opt")], "hp_setup", "exec"))
LABF = f"{H}/heading_user_labels.jsonl"; USERW = f"{H}/heading_probe_user.pt"; SE = np.sin(np.radians(15.0)); LOCK = threading.Lock()
XR = np.load(f"{H}/crops224.npy", mmap_mode="r"); XS = np.load(f"{HS}/crops224.npy", mmap_mode="r"); SRC = {"run": XR, "seq": XS}
KP = {}                                                                         # mast foot + luff length (crop px) from the luff keypoints: anchors and scales the projected boat
for nm, Hd in (("run", H), ("seq", HS)):
    Zk = np.load(f"{Hd}/main_points_v2.npz"); TIPk = np.load(f"{Hd}/crops224_tips.npy")
    for n_, c in enumerate(Zk["crops"]):
        q = Zk["D"][n_][Zk["luff"]]; q = q[~np.isnan(q[:, 0])]
        if len(q) < 2: continue
        top = q[np.argmin(q[:, 1])]; bot = q[np.argmax(q[:, 1])]
        if TIPk[c, 2] >= 0.6 and TIPk[c, 1] < top[1]: top = TIPk[c, :2]
        lp = float(np.linalg.norm(top - bot)/1.115)
        if lp >= 20: KP[(nm, int(c))] = (bot.tolist(), lp)
try:                                                                            # per-frame scale fix (ground-plane line) for clip crops: mast length and column from the frame's line
    for r in pickle.load(open(f"{HS}/dino_obs_scalefix.pkl", "rb")):
        if r.get("scale_fixed") and ("seq", int(r["c"])) in KP: KP[("seq", int(r["c"]))] = ([r["mast_foot_crop"][0], KP[("seq", int(r["c"]))][0][1]], float(r["luff_px"]))
except FileNotFoundError: pass
pool = sorted(KP)
motion = {}                                                                     # clip crops: solved heading (= direction of travel) as camera heading
try:
    hpq = pickle.load(open(f"{HS}/seq_track4_r2_heading_prior.pkl", "rb"))
    for c, g in hpq.items(): motion[("seq", int(c))] = float(np.degrees(np.arctan2(g[0], g[1])))
except Exception: pass
hd = Head().to(dev); hd.load_state_dict(torch.load(USERW if os.path.exists(USERW) else f"{H}/heading_probe.pt")); hd.eval()
STATE = dict(ver=0, pred=None, training=False, log=[], batches=[])
def cam_h(v): return float((np.degrees(np.arctan2(v[0], -v[1]/SE)) + 180) % 360 - 180)    # image direction -> heading vs camera (0 away, +-90 sideways, 180 toward)
def predict_pool():
    out = []
    with torch.no_grad():
        for b in range(0, len(pool), 64): out.append(hd(tokens([SRC[s][c] for s, c in pool[b:b + 64]]))[0].cpu().numpy())
    STATE["pred"] = np.concatenate(out)
def labels():
    if not os.path.exists(LABF): return []
    return [json.loads(l) for l in open(LABF) if l.strip()]
def png(img): return base64.b64encode(cv2.imencode(".png", np.ascontiguousarray(img))[1]).decode()
def next_batch(n=12):
    L = labels(); done = {(l["src"], l["crop"]) for l in L}; P = STATE["pred"]
    A = np.array([cam_h(v) for v in P]); cnt = np.zeros(12)
    for l in L:
        if l["verdict"] != "skip": cnt[int(((cam_h([l["dx"], l["dy"]]) + 180) % 360)//30)] += 1
    idx = [i for i in range(len(pool)) if pool[i] not in done]; pick = []
    mot = [i for i in idx if pool[i] in motion and abs(motion[pool[i]]) < 60 or (pool[i] in motion and abs(motion[pool[i]]) > 120)]   # motion says away / toward
    rng.shuffle(mot); pick += mot[:3]
    order = np.argsort(cnt)
    for b in order[:6]:
        cand = [i for i in idx if int(((A[i] + 180) % 360)//30) == b and i not in pick]
        if cand: pick.append(int(rng.choice(cand)))
    rest = [i for i in idx if i not in pick]; pick += [int(x) for x in rng.choice(rest, n - len(pick), replace=False)]
    out = []
    for i in pick[:n]:
        s, c = pool[i]; v = P[i]/max(np.linalg.norm(P[i]), 1e-9)
        out.append(dict(i=int(i), src=s, crop=c, img=png(SRC[s][c]), pdx=float(v[0]), pdy=float(v[1]), pcam=cam_h(v), motion=motion.get((s, c)), foot=KP[(s, c)][0], lpx=KP[(s, c)][1]))
    return out
def retrain():
    global hd
    STATE["training"] = True; STATE["log"].append(time.strftime("%H:%M:%S") + " retraining ...")
    try:
        L = [l for l in labels() if l["verdict"] != "skip"]
        net = Head().to(dev); net.load_state_dict(torch.load(f"{H}/heading_probe.pt")); opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=0.05); net.train()
        items = [("a", i, lab[i]) for i in tr]*2 + [("u", (l["src"], l["crop"]), np.array([l["dx"], l["dy"]])/np.hypot(l["dx"], l["dy"])) for l in L]*3
        for ep in range(20):
            perm = rng.permutation(len(items))
            for b in range(0, len(perm), 32):
                ims, ys = [], []
                for j in perm[b:b + 32]:
                    kd, key, v = items[j]; im = IMG[key] if kd == "a" else SRC[key[0]][key[1]]; im, v = jitter(im, v); ims.append(im); ys.append(v)
                p, _ = net(tokens(ims)); y = torch.tensor(np.array(ys), dtype=torch.float32, device=dev)
                loss = (1 - F.cosine_similarity(p, y)).mean() + 0.1*((p.norm(dim=1) - 1)**2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad(): pa = net(tokens([IMG[i] for i in te]))[0].cpu().numpy()
        bs = np.mean(np.sign(pa[:, 0]) == np.sign(lab[te, 0]))
        with LOCK:
            hd = net; torch.save(net.state_dict(), USERW); predict_pool(); STATE["ver"] += 1
        STATE["log"].append(time.strftime("%H:%M:%S") + f" model v{STATE['ver']}: trained on {len(L)} of your labels + {len(tr)} approved; approved held-out bow side {bs:.3f} (base 0.864)")
    except Exception as e: STATE["log"].append(f"retrain failed: {e!r}")
    STATE["training"] = False
app = Flask(__name__)
@app.get("/drag")
def drag(): return PAGE
@app.get("/")
def pick(): return PAGE_PICK
QUEUE = []
@app.get("/item")
def item():
    with LOCK:
        if not QUEUE: QUEUE.extend(next_batch())
        return jsonify(item=QUEUE.pop(0), ver=STATE["ver"])
@app.post("/pick")
def pick_submit():
    d = request.get_json(); l = d["label"]; l.update(time=time.time(), model_ver=d["ver"])
    with open(LABF, "a") as f: f.write(json.dumps(l) + "\n")
    if l["verdict"] != "skip":
        err = abs((l["cam"] - l["pcam"] + 180) % 360 - 180); cur = STATE.setdefault("cur", dict(ver=d["ver"], right=0, n=0))
        if cur["ver"] != d["ver"]: cur = STATE["cur"] = dict(ver=d["ver"], right=0, n=0)
        cur["n"] += 1; cur["right"] += int(err < 45)
        if cur["n"] == 12: STATE["batches"].append(dict(cur)); STATE["cur"] = dict(ver=d["ver"], right=0, n=0)
    return jsonify(ok=True)
@app.get("/batch")
def batch():
    with LOCK: return jsonify(items=next_batch(), ver=STATE["ver"])
@app.post("/submit")
def submit():
    d = request.get_json(); n_ok = n = 0
    with open(LABF, "a") as f:
        for l in d["labels"]:
            l.update(time=time.time(), model_ver=d["ver"]); f.write(json.dumps(l) + "\n")
            if l["verdict"] == "skip": continue
            n += 1; err = abs((cam_h([l["dx"], l["dy"]]) - l["pcam"] + 180) % 360 - 180); n_ok += (l["verdict"] == "agree") or err < 45
    if n: STATE["batches"].append(dict(ver=d["ver"], right=n_ok, n=n))
    return jsonify(ok=True)
@app.post("/retrain")
def rt():
    if not STATE["training"]: threading.Thread(target=retrain, daemon=True).start()
    return jsonify(ok=True)
@app.get("/status")
def status():
    L = labels(); return jsonify(n=len([l for l in L if l["verdict"] != "skip"]), training=STATE["training"], ver=STATE["ver"], log=STATE["log"][-6:], batches=STATE["batches"][-15:])
PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>Heading labels</title><style>
body{font:14px system-ui,sans-serif;background:#1d232a;color:#e6e9ec;margin:0;padding:12px 16px}h1{font-size:18px;margin:0 0 6px}
#bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:10px}button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid #5a6672;background:#2c353f;color:#e6e9ec;cursor:pointer}
button.primary{background:#2f7d4f;border-color:#3f9c66}#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(236px,1fr));gap:10px}
.card{background:#262e37;border-radius:8px;padding:6px;border:2px solid transparent}.card.agree{border-color:#3f9c66}.card.drawn{border-color:#e0b23c}.card.skip{opacity:.45}
canvas{width:224px;height:224px;cursor:crosshair;display:block;border-radius:4px}.row{display:flex;gap:6px;margin-top:5px;align-items:center}.meta{font-size:12px;color:#9aa6b2}
#hist span{display:inline-block;margin-right:6px;font-variant-numeric:tabular-nums}.good{color:#6fd39a}.bad{color:#f08a7a}#log{font-size:12px;color:#9aa6b2;white-space:pre-line}
</style></head><body><h1>Heading labels</h1>
<div class=meta>Yellow arrow = the model's bow direction. If it's right press <b>Right</b>. If not, drag on the image from the STERN to the BOW. <b>Skip</b> if you can't tell. Then submit.</div>
<div id=bar><button class=primary id=sub>Submit batch</button><button id=rt>Retrain model</button><span id=stat></span></div>
<div id=hist></div><div id=log></div><div id=grid></div>
<script>
let items=[],ver=0;const g=document.getElementById('grid');
function arrow(ctx,x0,y0,dx,dy,col,w){const L=80,x1=x0+dx*L,y1=y0+dy*L,a=Math.atan2(dy,dx);ctx.strokeStyle=col;ctx.fillStyle=col;ctx.lineWidth=w;ctx.beginPath();ctx.moveTo(x0-dx*L*.6,y0-dy*L*.6);ctx.lineTo(x1,y1);ctx.stroke();
 ctx.beginPath();ctx.moveTo(x1,y1);ctx.lineTo(x1-14*Math.cos(a-.4),y1-14*Math.sin(a-.4));ctx.lineTo(x1-14*Math.cos(a+.4),y1-14*Math.sin(a+.4));ctx.fill()}
function draw(it){const c=it.cv,ctx=c.getContext('2d');ctx.drawImage(it.im,0,0);arrow(ctx,112,112,it.pdx,it.pdy,'#ffd400',3);
 if(it.dr){ctx.strokeStyle='#3cff8a';ctx.lineWidth=3;const[a,b]=it.dr;ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.stroke();const n=Math.hypot(b[0]-a[0],b[1]-a[1])||1;arrow(ctx,b[0]-(b[0]-a[0])/n*1,b[1]-(b[1]-a[1])/n*1,(b[0]-a[0])/n,(b[1]-a[1])/n,'#3cff8a',0.01)}}
function setv(it,v){it.verdict=v;it.card.className='card '+(v||'')}
async function load(){const r=await fetch('/batch');const d=await r.json();items=d.items;ver=d.ver;g.innerHTML='';
 for(const it of items){const card=document.createElement('div');card.className='card';const cv=document.createElement('canvas');cv.width=224;cv.height=224;
  const row=document.createElement('div');row.className='row';const ok=document.createElement('button');ok.textContent='Right';const sk=document.createElement('button');sk.textContent='Skip';
  const m=document.createElement('div');m.className='meta';m.textContent=`${it.src} #${it.crop}  model ${it.pcam.toFixed(0)}°`+(it.motion!=null?`  motion ${it.motion.toFixed(0)}°`:'');
  row.append(ok,sk);card.append(cv,row,m);g.append(card);Object.assign(it,{cv,card,verdict:null,dr:null});it.im=new Image();it.im.onload=()=>draw(it);it.im.src='data:image/png;base64,'+it.img;
  ok.onclick=()=>{it.dr=null;setv(it,'agree');draw(it)};sk.onclick=()=>{setv(it,'skip')};let s=null;
  const pos=e=>{const r=cv.getBoundingClientRect();return[(e.clientX-r.left)*224/r.width,(e.clientY-r.top)*224/r.height]};
  cv.onpointerdown=e=>{s=pos(e);cv.setPointerCapture(e.pointerId)};cv.onpointermove=e=>{if(s){it.dr=[s,pos(e)];draw(it)}};
  cv.onpointerup=e=>{if(!s)return;const p=pos(e);if(Math.hypot(p[0]-s[0],p[1]-s[1])>12){it.dr=[s,p];setv(it,'drawn')}s=null;draw(it)}}}
document.getElementById('sub').onclick=async()=>{const labels=items.filter(i=>i.verdict).map(i=>{let dx=i.pdx,dy=i.pdy;if(i.verdict==='drawn'){dx=i.dr[1][0]-i.dr[0][0];dy=i.dr[1][1]-i.dr[0][1]}
 return{src:i.src,crop:i.crop,verdict:i.verdict,dx,dy,pdx:i.pdx,pdy:i.pdy,pcam:i.pcam}});await fetch('/submit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({labels,ver})});load();poll()};
document.getElementById('rt').onclick=async()=>{await fetch('/retrain',{method:'POST'});poll()};
async function poll(){const d=await (await fetch('/status')).json();document.getElementById('stat').textContent=`${d.n} labels · model v${d.ver}`+(d.training?' · retraining…':'');
 document.getElementById('hist').innerHTML='Model right before you labelled (per batch): '+d.batches.map(b=>`<span class=${b.right*2>b.n?'good':'bad'}>v${b.ver} ${b.right}/${b.n}</span>`).join('');
 document.getElementById('log').textContent=d.log.join('\n');if(d.training)setTimeout(poll,3000)}
load();poll();
</script></body></html>"""
PAGE_PICK = r"""<!doctype html><html><head><meta charset=utf-8><title>Heading picker</title><style>
body{font:14px system-ui,sans-serif;background:#1d232a;color:#e6e9ec;margin:0;padding:12px 16px}h1{font-size:18px;margin:0 0 4px}
.meta{font-size:12px;color:#9aa6b2}button{font:inherit;padding:6px 12px;border-radius:6px;border:1px solid #5a6672;background:#2c353f;color:#e6e9ec;cursor:pointer}
#bar{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:8px 0}#ring{position:relative;width:700px;height:700px;max-width:100%}
#ring canvas{position:absolute;border-radius:6px;cursor:pointer;border:2px solid #39434d}#ring canvas.cand:hover{border-color:#ffd400}#ring canvas.model{border-color:#e0b23c;border-style:dashed}
#center{cursor:default!important;border-color:#5a6672!important}#hist span{display:inline-block;margin-right:6px;font-variant-numeric:tabular-nums}.good{color:#6fd39a}.bad{color:#f08a7a}#log{font-size:12px;color:#9aa6b2;white-space:pre-line}
</style></head><body><h1>Heading picker</h1>
<div class=meta>Each tile is this crop with a 3D boat drawn at one heading as the drone sees it (red dot = bow, orange = mast, magenta = forestay). The compass in the corner is the same heading from above (up = sailing away from the camera). Click the tile that matches. Dashed tile = the model's guess.</div>
<div id=bar><button id=skip>Can't tell (skip)</button><button id=rt>Retrain model</button><label class=meta>elevation <input id=el type=range min=5 max=40 value=15> <span id=elv>15</span>°</label><span id=stat></span></div>
<div id=hist></div><div id=log></div><div id=info class=meta></div><div id=ring></div>
<script>
const ring=document.getElementById('ring');let it=null,ver=0,img=new Image();
const HULL=[[1.3,0],[0.9,0.55],[0.2,0.8],[-1.2,0.8],[-2.9,0.66],[-2.9,-0.66],[-1.2,-0.8],[0.2,-0.8],[0.9,-0.55]];   // metres, x forward from the mast, y port
function proj(b,h,E,s,foot){const f=[Math.sin(h),Math.cos(h)],l=[-Math.cos(h),Math.sin(h)];const X=b[0]*f[0]+b[1]*l[0],Y=b[0]*f[1]+b[1]*l[1],Z=b[2]||0;
 return[foot[0]+X*s,foot[1]-(Y*Math.sin(E)+Z*Math.cos(E))*s]}
function tile(cv,hdeg,isCenter){const ctx=cv.getContext('2d');const S=cv.width,k=S/224;ctx.drawImage(img,0,0,S,S);if(isCenter)return;
 const E=document.getElementById('el').value*Math.PI/180,h=hdeg*Math.PI/180,s=it.lpx/3.556*k,foot=[it.foot[0]*k,it.foot[1]*k];
 const P=HULL.map(b=>proj(b,h,E,s,foot));ctx.fillStyle='rgba(60,220,120,0.35)';ctx.strokeStyle='#3cdc78';ctx.lineWidth=2;ctx.beginPath();P.forEach((p,i)=>i?ctx.lineTo(p[0],p[1]):ctx.moveTo(p[0],p[1]));ctx.closePath();ctx.fill();ctx.stroke();
 const top=proj([0,0,5.2],h,E,s,foot),bow=proj([1.3,0,0],h,E,s,foot),hd=proj([0,0,4.2],h,E,s,foot);
 ctx.strokeStyle='#ff9a1f';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(foot[0],foot[1]);ctx.lineTo(top[0],top[1]);ctx.stroke();
 ctx.strokeStyle='#ff4fd8';ctx.beginPath();ctx.moveTo(bow[0],bow[1]);ctx.lineTo(hd[0],hd[1]);ctx.stroke();ctx.fillStyle='#ff2a2a';ctx.beginPath();ctx.arc(bow[0],bow[1],4,0,7);ctx.fill();
 const cx=S-18,cy=18;ctx.fillStyle='rgba(0,0,0,.55)';ctx.beginPath();ctx.arc(cx,cy,15,0,7);ctx.fill();ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.moveTo(cx-Math.sin(h)*10,cy+Math.cos(h)*10);ctx.lineTo(cx+Math.sin(h)*12,cy-Math.cos(h)*12);ctx.stroke();
 ctx.fillStyle='#ff2a2a';ctx.beginPath();ctx.arc(cx+Math.sin(h)*12,cy-Math.cos(h)*12,3,0,7);ctx.fill();ctx.fillStyle='#fff';ctx.font='11px system-ui';ctx.fillText(hdeg+'°',4,S-5)}
function layout(){ring.innerHTML='';const W=Math.min(700,ring.clientWidth||700),T=Math.round(W*0.2),C=Math.round(W*0.36),R=W/2-T/2-4;
 const c0=document.createElement('canvas');c0.id='center';c0.width=c0.height=C;c0.style.left=(W/2-C/2)+'px';c0.style.top=(W/2-C/2)+'px';ring.append(c0);tile(c0,0,true);
 let best=-1,bd=1e9;for(let j=0;j<12;j++){const d=Math.abs(((j*30-it.pcam+540)%360)-180);if(d<bd){bd=d;best=j}}
 for(let j=0;j<12;j++){const hd=j*30>180?j*30-360:j*30;const a=j*30*Math.PI/180;const cv=document.createElement('canvas');cv.width=cv.height=T;cv.className='cand'+(j===best?' model':'');
  cv.style.left=(W/2+Math.sin(a)*R-T/2)+'px';cv.style.top=(W/2-Math.cos(a)*R-T/2)+'px';ring.append(cv);tile(cv,hd,false);cv.onclick=()=>send('pick',hd)}}
async function load(){const d=await (await fetch('/item')).json();it=d.item;ver=d.ver;img=new Image();img.onload=layout;img.src='data:image/png;base64,'+it.img;
 document.getElementById('info').textContent=`${it.src} #${it.crop} · model ${it.pcam.toFixed(0)}°`+(it.motion!=null?` · motion ${it.motion.toFixed(0)}°`:'')}
async function send(v,hd){const E=document.getElementById('el').value*Math.PI/180;let dx=0,dy=0;if(v==='pick'){dx=Math.sin(hd*Math.PI/180);dy=-Math.cos(hd*Math.PI/180)*Math.sin(E);const n=Math.hypot(dx,dy);dx/=n;dy/=n}
 await fetch('/pick',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({ver,label:{src:it.src,crop:it.crop,verdict:v,cam:hd,elev:+document.getElementById('el').value,dx,dy,pcam:it.pcam}})});load();poll()}
document.getElementById('skip').onclick=()=>send('skip',0);document.getElementById('el').oninput=e=>{document.getElementById('elv').textContent=e.target.value;if(it)layout()};
document.getElementById('rt').onclick=async()=>{await fetch('/retrain',{method:'POST'});poll()};
async function poll(){const d=await (await fetch('/status')).json();document.getElementById('stat').textContent=`${d.n} labels · model v${d.ver}`+(d.training?' · retraining…':'');
 document.getElementById('hist').innerHTML='Model right (within 45°) before you labelled, per 12: '+d.batches.map(b=>`<span class=${b.right*2>b.n?'good':'bad'}>v${b.ver} ${b.right}/${b.n}</span>`).join('');
 document.getElementById('log').textContent=d.log.join('\n');if(d.training)setTimeout(poll,3000)}
load();poll();
</script></body></html>"""
if __name__ == "__main__":
    predict_pool(); print(f"pool {len(pool)} crops predicted; serving http://127.0.0.1:{PORT}", flush=True)
    app.run(host="127.0.0.1", port=PORT, threaded=True)
