"""Per-boat hull/sail segmentation from SAM 3 concept prompts.

Only three part concepts actually ground on this footage -- "hull", "person"
and "sail". Tested at raised sensitivity, "bow", "stern", "rudder", "boom" and
"jib" return nothing at any threshold, and "mast"/"forestay"/"stern" return
sail-shaped blobs at low score (0.26-0.39 against 0.94 for "sail"), i.e. the
nearest concept the model knows rather than the spar or the transom.

So: take the boat instance mask as the domain, merge person into hull (the
crew sit in the hull and belong with it for pose purposes), and assign every
pixel inside the boat a soft hull-vs-sail label from the raw mask
probabilities. That gives a grounded 2-part representation rather than
arbitrary clusters with heuristic names.
"""
from __future__ import annotations
import numpy as np
import torch


def objects_all(model, proc, video, prompt, frames=None, dtype=torch.bfloat16,
                device="cuda"):
    """Per-OBJECT probability fields, one propagation, many frames.

    heat_all collapses objects with np.maximum, which is right for a part
    concept ("hull") but wrong for an instance concept ("sailboat"): two boats
    that touch or overlap in the image merge into one connected component, and
    a mesh fit then tries to match one hull to a crowd. SAM 3 already tracks
    them as separate objects, so keep the ids instead of throwing them away.

    Returns {frame_idx: {obj_id: HxW float32 probability field}}.
    """
    want = None if frames is None else set(int(f) for f in frames)
    sess = proc.init_video_session(video=video, inference_device=device,
                                   inference_state_device="cpu",
                                   processing_device="cpu",
                                   video_storage_device="cpu", dtype=dtype)
    proc.add_text_prompt(inference_session=sess, text=prompt)
    out = {}
    with torch.inference_mode():
        for o in model.propagate_in_video_iterator(inference_session=sess,
                                                   show_progress_bar=False):
            if want is not None and o.frame_idx not in want:
                continue
            per = {}
            for oid, lr in (o.obj_id_to_mask or {}).items():
                per[int(oid)] = torch.sigmoid(lr.float()).squeeze().cpu().numpy()
            if per:
                out[int(o.frame_idx)] = per
    del sess
    return out


def heat_all(model, proc, video, prompt, frames=None, dtype=torch.bfloat16,
             device="cuda"):
    """Max-over-objects probability fields for MANY frames in ONE propagation.

    heat_for() below builds a session and propagates the entire clip to return
    a single frame, so asking for n frames cost n full propagations and threw
    away all the rest -- 18 calls over a 40-frame clip did 720 frame-passes to
    get 18 heatmaps. Propagation is sequential and stateful, so the frames can
    only be collected on the way past: do that once.

    frames: iterable of frame indices, or None for every frame.
    Returns {frame_idx: HxW float32 probability field}.
    """
    want = None if frames is None else set(int(f) for f in frames)
    sess = proc.init_video_session(video=video, inference_device=device,
                                   inference_state_device="cpu",
                                   processing_device="cpu",
                                   video_storage_device="cpu", dtype=dtype)
    proc.add_text_prompt(inference_session=sess, text=prompt)
    out_by_frame = {}
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(inference_session=sess,
                                                     show_progress_bar=False):
            if want is not None and out.frame_idx not in want:
                continue
            H = None
            for _oid, lr in (out.obj_id_to_mask or {}).items():
                p = torch.sigmoid(lr.float()).squeeze().cpu().numpy()
                H = p if H is None else np.maximum(H, p)
            if H is not None:
                out_by_frame[int(out.frame_idx)] = H
    del sess
    return out_by_frame


def heat_for(model, proc, video, prompt, frame_idx, dtype=torch.bfloat16,
             device="cuda"):
    """Max-over-objects probability field at one frame, full video resolution.

    Uses the RAW low-resolution logits from the model output; postprocess
    would threshold these into binaries and discard the gradient we want.
    For more than one frame use heat_all: this runs a whole propagation.
    """
    sess = proc.init_video_session(video=video, inference_device=device,
                                   inference_state_device="cpu",
                                   processing_device="cpu",
                                   video_storage_device="cpu", dtype=dtype)
    proc.add_text_prompt(inference_session=sess, text=prompt)
    H = None
    with torch.inference_mode():
        for out in model.propagate_in_video_iterator(inference_session=sess,
                                                     show_progress_bar=False):
            if out.frame_idx != frame_idx:
                continue
            for _oid, lr in (out.obj_id_to_mask or {}).items():
                p = torch.sigmoid(lr.float()).squeeze().cpu().numpy()
                H = p if H is None else np.maximum(H, p)
    del sess
    return H


def segment_boat(boat_mask, hull_p, sail_p, person_p=None, margin=0.05,
                 person_mode="ignore", person_thresh=0.5):
    """Soft and hard hull/sail labels inside one boat mask.

    person_mode:
      "ignore" (default) crew pixels are excluded from BOTH labels and
          returned as `ignore`. The crew are not part of the boat's geometry,
          so a mesh covering them is neither right nor wrong -- scoring them
          either way just adds noise to the fit. They move, hike out past the
          gunwale and change silhouette with every frame.
      "hull"  the old behaviour: crew merged into the hull, which rewarded a
          hull silhouette for covering a hiking sailor.

    Returns dict with:
      p_hull   per-pixel P(hull) = hull/(hull+sail), 0.5 where undecided
      label    0 hull, 1 sail, -1 outside or undecided
      ignore   crew pixels to be scored as neither (empty unless "ignore")
      coverage fraction of the boat mask that got a confident label
    """
    b = np.asarray(boat_mask, bool)
    h = np.asarray(hull_p, np.float32).copy()
    ign = np.zeros_like(b)
    if person_p is not None:
        pp = np.asarray(person_p, np.float32)
        if person_mode == "hull":
            h = np.maximum(h, pp)
        else:
            ign = b & (pp > person_thresh)
    s = np.asarray(sail_p, np.float32)
    tot = h + s
    p_hull = np.where(tot > 1e-6, h / np.maximum(tot, 1e-6), 0.5)
    lab = np.full(b.shape, -1, np.int8)
    decided = b & (tot > margin)
    lab[decided & (p_hull >= 0.5)] = 0
    lab[decided & (p_hull < 0.5)] = 1
    lab[ign] = -1                      # crew: neither hull nor sail
    return {"p_hull": np.where(b, p_hull, np.nan), "label": lab, "ignore": ign,
            "coverage": float(decided.sum()) / max(int(b.sum()), 1)}
