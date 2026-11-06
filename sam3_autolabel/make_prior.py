"""Continuation prior for a forward-extension chunk: the previous chunk's solved boat positions over the overlap, expressed in
the new chunk's frame (its camera at t=0 is the origin, and that camera is the previous chunk's camera at frame dd), keyed by
the new chunk's track ids (matched by box IoU over the overlap). seq_track4 pulls those boats toward them (PRIOR=...), so the
new chunk inherits position, rotation and SCALE instead of re-deciding them from its own priors.
usage: make_prior.py PREV_DIR CUR_DIR DD OUT.pkl
Backward (DD < 0): PREV_DIR is the LATER chunk, starting at frame -DD of the new chunk; its positions (its camera at t=0 is its
origin) become a prior anchored at the new chunk's own camera at frame -DD (seq_track4 adds C[a] + R(TH[a]) x)."""
import sys, os, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from solve_choice import choose
PREV, CUR, DD, OUT = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
def chosen(D):
    b = choose(D)
    return (b[2], b[1]) if b else None
def boxes(D):
    meta = pickle.load(open(f"{D}/seq_meta.pkl", "rb")); NT = pickle.load(open(f"{D}/retrack.pkl", "rb")) if os.path.exists(f"{D}/retrack.pkl") else None; out = {}
    for ci, m in enumerate(meta):
        tr = NT.get(ci) if NT else m["track"]
        if tr is not None: out.setdefault(tr, {})[m["gfi"]] = m["box"]
    return out
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); I = ix*iy
    return I/((a[2] - a[0])*(a[3] - a[1]) + (b[2] - b[0])*(b[3] - b[1]) - I + 1e-9)
S = chosen(PREV)[1]; bs = list(S["boats"]); TP = S["p"].shape[1]; PB, CB = boxes(PREV), boxes(CUR)
if DD >= 0:                                                                       # forward: prev frames DD.. = new frames 0..
    th, c = S["th"][DD], S["c"][DD]; Rt = np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])   # R(th)^T: prev world -> new chunk frame
    pairs = [(t, t + DD) for t in range(TP - DD)]; anchor = 0
else:                                                                             # backward: new frames A.. = later chunk frames 0..
    A = -DD; NC = max(max(v) for v in CB.values()) + 1; Rt, c = np.eye(2), np.zeros(2); pairs = [(A + t, t) for t in range(NC - A)]; anchor = A
prior = {}
for tr, bx in CB.items():
    best = (0.4, None)
    for ptr, pbx in PB.items():
        v = [iou(bx[tc], pbx[tp]) for tc, tp in pairs if tc in bx and tp in pbx]
        if v and np.mean(v) > best[0]: best = (np.mean(v), ptr)
    if best[1] in bs:
        k = bs.index(best[1]); prior[tr] = [(tc, *(Rt @ (S["p"][k, tp] - c))) for tc, tp in pairs if tp < TP and S["seen"][k, tp]]
prior = {k: v for k, v in prior.items() if v}
pickle.dump(dict(prior=prior, anchor=anchor), open(OUT, "wb")); DD = abs(DD)
print(f"continuation prior: {len(prior)} boats, {sum(len(v) for v in prior.values())} boat-frames from {os.path.basename(PREV)} frames {DD}..{TP-1}")
