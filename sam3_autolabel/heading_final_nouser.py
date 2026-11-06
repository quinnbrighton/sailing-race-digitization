"""Final heading head: approved fits + all gated discovered labels + the user's picks, frozen DINO. Saves heading_probe_disc_nouser.pt."""
import sys, os, glob, json, pickle, numpy as np, torch
LBL = sys.argv[1:]; sys.argv = sys.argv[:1]; os.environ["CONFIGS"] = "none"
src = open("heading_discovered.py").read(); exec(compile(src[:src.index("truth = np.array")].replace("LABF = sys.argv[1:]", "LABF = LBL"), "hd_setup", "exec"))
items = [(IMG[i], lab[i]) for i in tr]*2 + [(crop(d["seq"], d["crop"]), np.array([d["dx"], d["dy"]])) for d in DL] 
net = train(items, ep=15); torch.save(net.state_dict(), f"{H}/heading_probe_disc_nouser.pt")
with torch.no_grad(): pa = net(tokens([IMG[i] for i in te]))[0].cpu().numpy()
print(f"saved heading_probe_disc_nouser.pt: {len(items)} training items; approved held-out bow side {np.mean(np.sign(pa[:, 0]) == np.sign(lab[te, 0])):.3f}")
