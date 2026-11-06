# Overnight report (2026-10-30)

## Static points (buoys) — shot 14-75 s of the clip
- Detection: strict set (bright/compact/persistent, now incl. red/yellow marks) seeds the water-plane homography; loose candidates admitted only if they follow it (wave glints drift together and otherwise win RANSAC).
- Clusters vs dispersed: tracks within 40 px of each other = a boat. Solve on DISPERSED buoys only, then triangulate each cluster held-out: anchored ones stay put (coach boat kept), the drifting far cluster (ref boat) dropped.
- Key fix: horizon row and camera height must be one smooth robust fit per shot. Per-frame values jumped at 45-60 s and caused every late buoy to be rejected. After the fix: 116/120 -> final 109 buoys, 1 disagreeing (median resid 0.69).
- More static points: CNN-filtered looser detection found 41 new candidates; 37 (90%) hold when triangulated from the solved camera. Adding them (146 points): boats move only 1.6 m median.
- Buoy CNN (harvest_night/buoy_cnn.pt): later frames of the same shot AP 0.63 (chance 0.004), 91% recall @ 50% precision; on 6 OTHER shots AP 0.24 (~1400x chance), 75% recall, 0.06% false-positive rate.

## Discovered heading labels -> DINO heading
- 24 more 20 s segments run through SAM3 + fit-free pipeline + buoy-anchored solve (harvest_night/seg_*). 6 pass the gates (+ shot 2) = 1629 labels. The early low shot (0-130 s, horizon in view) fails the buoy geometry and is correctly gated out. Caveat: passing segments keep only 1-6 buoys each.
- On the user's 44 picks (5 folds by boat group), within 45 deg: approved-only 64%, +user picks 84%, +discovered labels ~90% (4 seeds; shot2-only / strict / all segments are indistinguishable, +-3%). Away views 90-100%. Approved held-out bow side 0.88-0.91 (base 0.864).
- Fine-tuning DINO's last 2 blocks: no clear gain over the frozen head (93% vs 95% one seed; approved 0.905).
- Saved: harvest_run/heading_probe_disc_nouser.pt (approved + all discovered; approved held-out bow side 0.932) — recommended. heading_probe_disc.pt also includes user picks (0.841, likely seed noise).

## Final map (harvest_seq/topdown_final_small.mp4)
- New headings + 146 static points: without any tack prior the tacking angle is now 64 deg (was 46); with the tack prior 83 deg and DINO agrees with the solve 96% (was 86%). 3.0 kn, 143/146 buoys agree.

## Notes
- Display kept off by harvest_night/dpms_off_loop.sh — stop with: pkill -f dpms_off_loop
- Scripts now take SEQ_DIR / F0 env (defaults unchanged for harvest_seq). Backups of edited scripts in harvest_night/bak/.
