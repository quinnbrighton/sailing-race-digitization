"""Drop edge-sliver boxes from an existing label set (no re-run needed)."""
import sys, glob, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from sam3_label import is_edge_sliver
W, H = 1920, 1080
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
(dst / "labels").mkdir(parents=True, exist_ok=True)
kept = dropped = 0
for f in sorted((src / "labels").glob("*.txt")):
    out = []
    for l in open(f):
        p = l.split()
        if len(p) != 5:
            continue
        cx, cy, w, h = (float(x) for x in p[1:])
        box = ((cx - w/2)*W, (cy - h/2)*H, (cx + w/2)*W, (cy + h/2)*H)
        if is_edge_sliver(box, W, H):
            dropped += 1
            continue
        out.append(l.rstrip("\n")); kept += 1
    (dst / "labels" / f.name).write_text("\n".join(out) + ("\n" if out else ""))
for extra in ("data.yaml",):
    if (src / extra).exists():
        (dst / extra).write_text((src / extra).read_text())
print(f"kept {kept}, dropped {dropped} edge slivers -> {dst}")
