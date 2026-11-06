"""Smooth camera geometry for one shot: robust quadratic in time for the horizon row and for the frame-line slope
(camera height = mast length / slope), from scale_fix's per-frame lines.  usage: geometry_fit.py SCALEFIX OUT_GEOM OUT_SF T0 T1 FOCAL"""
import sys, pickle, numpy as np
F = pickle.load(open(sys.argv[1], "rb")); T0, T1, FOC = int(sys.argv[4]), int(sys.argv[5]), float(sys.argv[6])
hz, A, nb = F["horizon"], F["AB"][:, 0], F["nboats"]; t = np.arange(len(hz)); m = (t >= T0) & (t < T1) & (nb >= 3) & np.isfinite(hz) & (A > 0)
def robust_poly(x, y, deg=2):
    w = np.ones(len(x))
    for _ in range(10):
        p = np.polyfit(x, y, deg, w=w); r = y - np.polyval(p, x); s = 1.4826*np.median(np.abs(r)) + 1e-6; u = r/(4.685*s); w = np.where(np.abs(u) < 1, (1 - u**2)**2, 0.0)
    return p
deg = 2 if m.sum() >= 15 else 1
hs = np.polyval(robust_poly(t[m], hz[m], deg), t); As = np.polyval(robust_poly(t[m], A[m], deg), t)
pickle.dump(dict(horizon_smooth=hs, focal=FOC), open(sys.argv[2], "wb")); F2 = dict(F); AB = F["AB"].copy(); AB[:, 0] = As; F2["AB"] = AB; pickle.dump(F2, open(sys.argv[3], "wb"))
print(f"geometry: horizon {hs[T0]:.0f} -> {hs[T1 - 1]:.0f} px, camera height {3.556/As[T0]:.1f} -> {3.556/As[T1 - 1]:.1f} m ({m.sum()} frames)")
