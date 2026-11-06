"""Auto-label boats in drone footage with SAM 3, emitting a YOLO dataset.

API notes (verified against the Transformers SAM3-video docs, not guessed):
  model     = Sam3VideoModel.from_pretrained("facebook/sam3", dtype=..., device_map="auto")
  processor = Sam3VideoProcessor.from_pretrained("facebook/sam3")
  session   = processor.init_video_session(video=frames, inference_device=...,
                  processing_device="cpu", video_storage_device="cpu", dtype=...)
  processor.add_text_prompt(inference_session=session, text="boat")
  for out in model.propagate_in_video_iterator(inference_session=session, ...):
      d = processor.postprocess_outputs(session, out)   # out.frame_idx
  d keys: object_ids, scores, boxes (XYXY abs), masks (N,H,W bool), prompt_to_obj_ids

PRE-LOADED mode is used deliberately (a whole video goes into init_video_session).
Streaming mode disables the hotstart heuristics that drop unmatched and duplicate
tracklets, because those need future frames; the docs call out that it yields more
false positives and duplicate tracks.
"""
from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

log = logging.getLogger("sam3_label")

CLASS_NAMES = ["sailboat", "motorboat"]
# BGR. CLASS drives the colour, not track id: the audit question is "did it
# split the dinghies from the RIBs", which must be answerable at thumbnail size.
CLASS_COLOURS = {0: (90, 220, 110), 1: (0, 150, 255)}

# (class_id, name, prompt aliases tried in order). Defined here, above Config,
# because Config's default references it.
CLASS_PROMPTS: list[tuple[int, str, list[str]]] = [
    (0, "sailboat", ["sailboat", "sailing dinghy", "boat with a sail"]),
    (1, "motorboat", ["motorboat", "motor boat", "inflatable boat"]),
]

# detect-then-classify (see section 8). Defined here because Config defaults
# reference them. The class is "motorboat" but the CLIP PHRASE is "powerboat":
# measured, "motorboat" ranks nearly as well (AUC 0.982) but mis-thresholds at
# 0.5 (acc 0.73) because CLIP leans toward "sail" in a sailing scene.
DETECT_PROMPTS: tuple[str, ...] = ("boat", "boats", "watercraft")
# (class_id, class_name, CLIP phrase)
CLIP_CLASSES: tuple[tuple[int, str, str], ...] = (
    (0, "sailboat", "sailboat"),
    (1, "motorboat", "powerboat"),
)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    video_dir: Path
    output_root: Path
    stride: int = 5
    # "detect_classify": ONE SAM 3 pass for boxes+tracking, then CLIP on the
    # crop for the class. Default, because classifying a ~107x155 crop beat
    # asking a concept model to separate a 420 from a RIB at 80 px inside a
    # 1008 px frame (AUC 1.000 vs the two-pass approach's unmeasured guess),
    # it halves inference, and it removes the cross-class conflict entirely.
    # "two_pass": the original sailboat/motorboat prompt pair + IoU conflict
    # resolution, kept because it needs no second model.
    mode: str = "detect_classify"
    detect_prompts: Sequence[str] = DETECT_PROMPTS
    clip_classes: Sequence[tuple] = CLIP_CLASSES
    clip_model: str = "openai/clip-vit-large-patch14"
    clip_margin: float = 0.25          # context around the hull, as measured
    # Sprinkle removal (see clean_mask): drop mask components below this
    # fraction of the largest. 0 disables it.
    clean_frac: float = 0.10
    mask_background: bool = False      # True suppresses neighbour bleed, UNMEASURED
    # Two classes. Each entry is (class_id, name, prompt aliases tried in order).
    classes: Sequence[tuple] = tuple(CLASS_PROMPTS)
    # Cross-class masks overlapping by at least this much are the same hull;
    # the higher-scoring class wins. Same-class overlaps are never suppressed.
    merge_iou: float = 0.5
    # One class per track (summed score) instead of per frame, so a boat cannot
    # flip type between consecutive frames.
    vote_tracks: bool = True
    prompts: Sequence[str] = ()   # legacy single-class path; unused when classes is set
    conf_threshold: float = 0.5
    force: bool = False
    # Pre-loaded inference holds EVERY frame of a session in host RAM at once:
    # the uint8 RGB stack plus the processed 1008px copy. Measured here, a
    # 591-frame session (segment_01 at stride 30) was killed by the OOM killer
    # with ~22 GB free -- no Python traceback, the process simply vanished.
    #
    # So the clip is split into chunks of `chunk_frames`, one session each, and
    # RAM is bounded by the CHUNK rather than the clip. 250 frames is ~1.5 GB
    # uint8 + ~1.5-3 GB processed.
    #
    # The cost is real and worth knowing: tracking does NOT cross a chunk
    # boundary. Track ids are namespaced per chunk ("c1:obj#3"), and SAM 3's
    # hotstart heuristics restart, so the first frames of each chunk get the
    # weaker treatment the docs warn about. Raise chunk_frames as far as RAM
    # allows to minimise the number of seams.
    chunk_frames: int = 100
    # Where SAM 3's per-object memory bank lives. "cpu" bounds GPU memory but
    # pays a host transfer every frame; "cuda" is faster when it fits.
    state_device: str = "cpu"
    # Hard truncation of the clip, applied at extraction. 0 = label all of it.
    max_frames_per_clip: int = 0
    video_glob: str = "*.mp4"
    jpeg_quality: int = 95
    min_box_area_px: int = 4
    # Visual audit outputs. Annotated stills are what you actually flip through;
    # the preview mp4 only shows ID switches in motion.
    audit_frames: bool = True
    contact_sheets: bool = True
    sheet_cols: int = 4
    sheet_rows: int = 3

    def __post_init__(self) -> None:
        self.video_dir = Path(self.video_dir)
        self.output_root = Path(self.output_root)
        if self.stride < 1:
            raise ValueError("stride must be >= 1")
        if self.mode not in ("detect_classify", "two_pass"):
            raise ValueError(f"mode must be detect_classify or two_pass, got {self.mode!r}")
        if not self.classes and not self.prompts and not self.detect_prompts:
            raise ValueError("need at least one class or prompt")


def output_paths(root: Path) -> dict[str, Path]:
    return {
        "images": root / "images",
        "labels": root / "labels",
        "tracks": root / "tracks",
        "previews": root / "previews",
        "audit": root / "audit",
        "sheets": root / "audit_sheets",
    }


def ensure_dirs(root: Path) -> dict[str, Path]:
    p = output_paths(root)
    for d in p.values():
        d.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- #
# 1. frame extraction
# --------------------------------------------------------------------------- #
def probe_fps(video: Path) -> float:
    """Source frame rate via ffprobe; falls back to 30.0 if unavailable."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=True).stdout.strip()
        num, _, den = out.partition("/")
        fps = float(num) / float(den or 1)
        return fps if fps > 0 else 30.0
    except Exception as e:  # noqa: BLE001 - ffprobe absence must not be fatal
        log.warning("ffprobe failed on %s (%s); assuming 30 fps", video.name, e)
        return 30.0


def extract_frames(video: Path, dest: Path, stride: int = 5,
                   max_frames: int = 0, quality: int = 2) -> list[Path]:
    """Decode every `stride`-th frame at FULL resolution into `dest`.

    Implemented with the ffmpeg binary rather than the ffmpeg-python wrapper:
    the select/vsync pair below is the part that actually matters and it is
    clearer (and easier to debug from a Colab log) written out directly.

    `select=not(mod(n,stride))` keeps frames 0, stride, 2*stride, ...;
    `-vsync vfr` stops ffmpeg re-timing the kept frames back to a constant rate,
    which would silently duplicate them.
    """
    dest.mkdir(parents=True, exist_ok=True)
    for old in dest.glob("*.jpg"):
        old.unlink()
    vf = f"select=not(mod(n\\,{stride}))"
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", vf,
           "-vsync", "vfr", "-q:v", str(quality)]
    if max_frames and max_frames > 0:
        cmd += ["-frames:v", str(max_frames)]
    cmd += [str(dest / "frame_%06d.jpg")]
    subprocess.run(cmd, check=True)
    frames = sorted(dest.glob("*.jpg"))
    log.info("%s: extracted %d frames (stride %d)", video.name, len(frames), stride)
    return frames


# --------------------------------------------------------------------------- #
# 2. mask -> YOLO box
# --------------------------------------------------------------------------- #
def clean_mask(mask: np.ndarray, min_frac: float = 0.10) -> np.ndarray:
    """Drop disconnected specks: SAM 3's "sprinkle removal", re-implemented.

    SAM 3 does this itself, but only when the optional `kernels` package is
    installed -- and `kernels` 0.17.2 is incompatible with transformers 5.7.0
    here ("Either a revision or a version must be specified"), so the model
    logs that NMS, hole filling and sprinkle removal are SKIPPED.

    The cost of skipping it, measured over one 100-frame chunk: 4.3% of
    detections came back oversized, and those masks held a median of 2
    components whose largest was a perfectly normal 96x130 px boat holding only
    54% of the mask area. One stray speck stretches the derived box across the
    frame -- frame 67 produced a 1414x475 box from an 88x130 boat plus 31
    specks.

    Components smaller than `min_frac` of the largest are removed. This does
    NOT merge or split genuine objects: a mask that is two comparable blobs
    (a boat plus its wake, or two boats the tracker fused) keeps both, because
    discarding half an object on an area heuristic would be a worse error than
    a loose box.
    """
    import cv2

    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[0]
    m = m.astype(np.uint8)
    nlab, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if nlab <= 2:                      # background + at most one component
        return m.astype(bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = 1 + np.flatnonzero(areas >= max(1.0, areas.max() * min_frac))
    return np.isin(lab, keep)


def split_components(dets: list[dict], min_frac: float = 0.10,
                     gap_ratio: float = 0.5) -> list[dict]:
    """Split a detection whose mask holds several well-separated blobs.

    SAM 3 sometimes returns ONE object id whose mask covers two different
    boats. Observed on frame 69 of segment_01: a single id held a 68x145
    sailboat and, 400 px away, a 172x39 motor launch -- so the derived box was
    439x320 and, worse, BOTH boats got one shared class. A loose box is a
    sloppy label; a shared class is a wrong one.

    Each component at least `min_frac` of the largest becomes its own
    detection, but only when the blobs are genuinely far apart: components
    whose gap is under `gap_ratio` x their own size stay together, so a hull
    separated from its sail by a crossing boat is not torn in two.
    """
    import cv2

    out = []
    for d in dets:
        m = d.get("mask")
        if m is None:
            out.append(d)
            continue
        a = np.asarray(m)
        a = a[0] if a.ndim == 3 else a
        a = a.astype(np.uint8)
        nlab, lab, stats, _ = cv2.connectedComponentsWithStats(a, connectivity=8)
        if nlab <= 2:
            out.append(d)
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = [1 + i for i in np.flatnonzero(areas >= max(1.0, areas.max() * min_frac))]
        if len(keep) <= 1:
            d["mask"] = (lab == keep[0]) if keep else a.astype(bool)
            out.append(d)
            continue
        boxes = [(stats[i, cv2.CC_STAT_LEFT], stats[i, cv2.CC_STAT_TOP],
                  stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT]) for i in keep]
        groups: list[list[int]] = []
        for idx, (x, y, w, h) in enumerate(boxes):
            placed = False
            for g in groups:
                for j in g:
                    X, Y, W, H = boxes[j]
                    gap_x = max(0, max(x, X) - min(x + w, X + W))
                    gap_y = max(0, max(y, Y) - min(y + h, Y + H))
                    if gap_x <= gap_ratio * max(w, W) and gap_y <= gap_ratio * max(h, H):
                        g.append(idx); placed = True; break
                if placed:
                    break
            if not placed:
                groups.append([idx])
        if len(groups) <= 1:
            d["mask"] = np.isin(lab, keep)
            out.append(d)
            continue
        # The LARGEST group keeps the parent's id verbatim. Measured: SAM's own
        # frame-to-frame id continuity is 99.8%, and renaming every part
        # (obj#3 -> obj#3a/obj#3b) threw that away -- continuity fell to 91.2%
        # overall and 59% on split detections, with median track length going
        # from 61 frames to 5. Fusion is also INTERMITTENT, so a boat that is
        # obj#5 unfused and obj#3a fused changes identity every time the
        # tracker fuses it. Keeping the parent id on the dominant part means
        # the main boat keeps SAM's association and only the extra part, which
        # had no stable identity to begin with, gets a derived one.
        areas_g = [sum(int(areas[keep[j] - 1]) for j in g) for g in groups]
        main = int(np.argmax(areas_g))
        order = sorted(range(len(groups)),
                       key=lambda gi: boxes[groups[gi][0]][0])   # left to right
        for gi, g in enumerate(groups):
            nd = dict(d)
            nd["mask"] = np.isin(lab, [keep[j] for j in g])
            if gi == main:
                nd["track"] = d["track"]
            else:
                # Position-ranked, not component-ranked, so the suffix is stable
                # while the boats keep their left-to-right order.
                nd["track"] = f"{d['track']}~{order.index(gi)}"
            nd["split_from"] = d["track"]
            out.append(nd)
    return out


def mask_to_box(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Tight pixel bounds of a boolean mask as (x0, y0, x1, y1), INCLUSIVE.

    Returns None for an empty mask -- a tracked object can be fully occluded on
    a given frame, which is not an error.
    """
    m = np.asarray(mask)
    if m.ndim == 3:            # (1, H, W) from a per-object mask
        m = m[0]
    m = m.astype(bool)
    if not m.any():
        return None
    ys = np.flatnonzero(m.any(axis=1))
    xs = np.flatnonzero(m.any(axis=0))
    return int(xs[0]), int(ys[0]), int(xs[-1]), int(ys[-1])


def masks_to_yolo(masks: Any, img_h: int, img_w: int, class_id: int = 0,
                  min_area_px: int = 0) -> tuple[list[tuple[int, float, float, float, float]], list[int]]:
    """Convert per-object masks to YOLO rows.

    Returns (rows, kept_indices) where each row is
    (class_id, cx, cy, w, h) normalised to [0, 1].

    Box extents are INCLUSIVE pixel bounds, so a mask spanning columns 20..39 is
    20 px wide, and its centre sits at 40.0 - i.e. on the outer edge of the last
    pixel, matching how YOLO treats a box drawn around those pixels.

    `kept_indices` lets the caller line rows back up with object ids and scores;
    objects whose mask is empty or below `min_area_px` are dropped, so the row
    list is not necessarily parallel to the input.
    """
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"bad image size {img_w}x{img_h}")
    arr = _to_numpy(masks)
    if arr is None or arr.size == 0:
        return [], []
    if arr.ndim == 2:                      # a single (H, W) mask
        arr = arr[None]
    rows: list[tuple[int, float, float, float, float]] = []
    kept: list[int] = []
    for i, m in enumerate(arr):
        box = mask_to_box(m)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        bw = (x1 - x0) + 1
        bh = (y1 - y0) + 1
        if bw * bh < min_area_px:
            continue
        cx = (x0 + x1 + 1) / 2.0
        cy = (y0 + y1 + 1) / 2.0
        rows.append((class_id,
                     _clip01(cx / img_w), _clip01(cy / img_h),
                     _clip01(bw / img_w), _clip01(bh / img_h)))
        kept.append(i)
    return rows, kept


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _to_numpy(x: Any) -> np.ndarray | None:
    """Tensor/array -> numpy, tolerating bfloat16 and CUDA residency."""
    if x is None:
        return None
    if isinstance(x, np.ndarray):
        return x
    if hasattr(x, "detach"):               # torch.Tensor
        t = x.detach()
        if hasattr(t, "is_floating_point") and t.is_floating_point():
            t = t.float()                  # numpy cannot view bfloat16
        return t.cpu().numpy()
    return np.asarray(x)


def _to_list(x: Any) -> list:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return list(x)
    arr = _to_numpy(x)
    return [] if arr is None else arr.reshape(-1).tolist()


def write_label_file(path: Path, rows: Iterable[tuple[int, float, float, float, float]]) -> int:
    """Write a YOLO .txt. An empty file is the correct label for a boat-free frame."""
    rows = list(rows)
    path.write_text("".join(
        f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n" for c, cx, cy, w, h in rows))
    return len(rows)


# --------------------------------------------------------------------------- #
# 3. SAM 3 video inference
# --------------------------------------------------------------------------- #
@dataclass
class ClipResult:
    clip: str
    prompt_used: str | None
    n_frames: int = 0
    n_boxes: int = 0
    track_ids: set = field(default_factory=set)
    per_class: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    per_frame: dict = field(default_factory=dict)   # frame stem -> detections
    prompts_tried: list = field(default_factory=list)


def load_model(model_id: str = "facebook/sam3", dtype: str = "bfloat16"):
    """Load SAM 3 video model + processor. bfloat16 + device_map='auto' per spec."""
    import torch
    from transformers import Sam3VideoModel, Sam3VideoProcessor

    td = getattr(torch, dtype)
    # `dtype=` is the current kwarg; older Transformers called it `torch_dtype`.
    try:
        model = Sam3VideoModel.from_pretrained(model_id, dtype=td, device_map="auto")
    except TypeError:
        model = Sam3VideoModel.from_pretrained(model_id, torch_dtype=td, device_map="auto")
    processor = Sam3VideoProcessor.from_pretrained(model_id)
    model.eval()
    return model, processor


def _frames_as_arrays(frame_paths: Sequence[Path]) -> np.ndarray:
    """Load extracted JPEGs as an RGB uint8 array (num_frames, H, W, 3)."""
    import cv2
    imgs = []
    for p in frame_paths:
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"could not read extracted frame {p}")
        imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if not imgs:
        return np.empty((0, 0, 0, 3), dtype=np.uint8)
    shapes = {i.shape for i in imgs}
    if len(shapes) != 1:
        raise RuntimeError(f"frames differ in size ({shapes}); SAM 3 needs one size per clip")
    return np.stack(imgs)


def _run_one_prompt(model, processor, video: np.ndarray, prompt: str,
                    conf_threshold: float, device: str, dtype: str,
                    show_progress_bar: bool = True,
                    state_device: str | None = None) -> dict[int, dict]:
    """Propagate ONE text prompt over a pre-loaded clip.

    Returns {frame_idx: {"object_ids", "scores", "masks", "boxes"}} with the
    confidence filter already applied.
    """
    import torch

    session = processor.init_video_session(
        video=video,
        inference_device=device,
        # The inference STATE is the per-object memory bank, and it grows with
        # both the number of objects and the number of frames. Left on the GPU
        # it OOMed a 11.6 GB card partway through a 250-frame chunk of a
        # 10-boat clip (10.2 GB allocated, failing inside
        # postprocess_outputs -> _apply_object_wise_non_overlapping_constraints).
        # On the host it costs a transfer per frame and bounds GPU use to the
        # model plus one frame's activations.
        inference_state_device=state_device or "cpu",
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=getattr(torch, dtype),
    )
    processor.add_text_prompt(inference_session=session, text=prompt)

    per_frame: dict[int, dict] = {}
    with torch.inference_mode():
        for model_outputs in model.propagate_in_video_iterator(
            inference_session=session,
            show_progress_bar=show_progress_bar,
        ):
            out = processor.postprocess_outputs(session, model_outputs)
            ids = _to_list(out.get("object_ids"))
            scores = _to_list(out.get("scores"))
            masks = _to_numpy(out.get("masks"))
            boxes = _to_numpy(out.get("boxes"))
            keep = [i for i, s in enumerate(scores) if s >= conf_threshold] \
                if scores else list(range(len(ids)))
            per_frame[int(model_outputs.frame_idx)] = {
                "object_ids": [ids[i] for i in keep] if ids else [],
                "scores": [scores[i] for i in keep] if scores else [],
                "masks": masks[keep] if masks is not None and masks.size else None,
                "boxes": boxes[keep] if boxes is not None and boxes.size else None,
            }
    del session
    _free(device)
    return per_frame


def _free(device: str) -> None:
    try:
        import gc, torch
        gc.collect()
        if "cuda" in str(device):
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def run_sam3_video(model, processor, frame_paths: Sequence[Path],
                   prompts: Sequence[str], conf_threshold: float = 0.5,
                   device: str = "cuda", dtype: str = "bfloat16",
                   show_progress_bar: bool = True) -> tuple[dict[int, dict], str | None, list[str]]:
    """Try each prompt in turn; keep the first that detects anything.

    Returns (per_frame, prompt_used, prompts_tried). `prompt_used` is None when
    no prompt found a boat -- the caller still writes empty labels for the clip.

    Note this runs one prompt per pass. SAM 3 can take a list of prompts and
    detect all of them in a single pass (sharing vision features), which is
    cheaper -- but it cannot express "fall back only if the previous one found
    nothing", which is what is wanted here: a clip that matches "boat" should
    not also accumulate whatever "dinghy" fires on.
    """
    video = _frames_as_arrays(frame_paths)
    if video.size == 0:
        return {}, None, []
    tried: list[str] = []
    for prompt in prompts:
        tried.append(prompt)
        per_frame = _run_one_prompt(model, processor, video, prompt,
                                    conf_threshold, device, dtype, show_progress_bar)
        n = sum(len(v["object_ids"]) for v in per_frame.values())
        log.info("  prompt %-10s -> %d detections over %d frames", repr(prompt), n, len(per_frame))
        if n > 0:
            return per_frame, prompt, tried
    return {}, None, tried


# --------------------------------------------------------------------------- #
# 4. preview video
# --------------------------------------------------------------------------- #
_PALETTE = [(255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
            (207, 210, 49), (72, 249, 10), (26, 147, 52), (0, 212, 187),
            (44, 153, 168), (0, 194, 255), (52, 69, 147), (100, 115, 255),
            (0, 24, 236), (132, 56, 255), (82, 0, 133), (203, 56, 255)]


def render_preview(frame_paths: Sequence[Path], per_frame: dict[int, dict],
                   out_path: Path, fps: float = 6.0, draw_masks: bool = True) -> Path | None:
    """Write an .mp4 with boxes and persistent track IDs drawn on each frame."""
    import cv2

    if not frame_paths:
        return None
    first = cv2.imread(str(frame_paths[0]), cv2.IMREAD_COLOR)
    if first is None:
        return None
    h, w = first.shape[:2]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             max(1.0, float(fps)), (w, h))
    if not writer.isOpened():
        log.warning("VideoWriter would not open for %s; skipping preview", out_path.name)
        return None
    try:
        for idx, fp in enumerate(frame_paths):
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if img is None:
                continue
            img = draw_annotations(img, per_frame.get(idx, {}), draw_masks=draw_masks)
            writer.write(img)
    finally:
        writer.release()
    return out_path


# --------------------------------------------------------------------------- #
# 5. per-clip driver
# --------------------------------------------------------------------------- #
def clip_is_done(clip_stem: str, root: Path) -> bool:
    """A clip counts as done once its tracks sidecar exists -- that file is
    written LAST, so a run interrupted mid-clip is correctly treated as unfinished."""
    return (output_paths(root)["tracks"] / f"{clip_stem}.json").exists()


def process_clip(video: Path, cfg: Config, model, processor,
                 device: str = "cuda", dtype: str = "bfloat16",
                 work_dir: Path | None = None, clip=None) -> ClipResult:
    stem = video.stem
    dirs = ensure_dirs(cfg.output_root)
    if clip_is_done(stem, cfg.output_root) and not cfg.force:
        log.info("%s: outputs exist, skipping (use force=True to redo)", stem)
        existing = json.loads((dirs["tracks"] / f"{stem}.json").read_text())
        return ClipResult(clip=stem, prompt_used=existing.get("prompt_used"),
                          n_frames=existing.get("n_frames", 0),
                          n_boxes=existing.get("n_boxes", 0),
                          track_ids=set(existing.get("track_ids", [])),
                          prompts_tried=existing.get("prompts_tried", []))

    work = Path(work_dir or (cfg.output_root / "_work")) / stem
    frames = extract_frames(video, work, cfg.stride, cfg.max_frames_per_clip)
    if not frames:
        log.warning("%s: no frames extracted", stem)
        return ClipResult(clip=stem, prompt_used=None)

    if cfg.mode == "detect_classify":
        size = cfg.chunk_frames if cfg.chunk_frames > 0 else len(frames)
        chunks = [(i, frames[i:i + size]) for i in range(0, len(frames), size)]
        if len(chunks) > 1:
            log.info("  %d frames -> %d chunked session(s) of <=%d "
                     "(tracking does not cross a chunk boundary)",
                     len(frames), len(chunks), size)
        per_frame, metas = {}, []
        for ci, (start, part) in enumerate(chunks):
            pf, m = run_sam3_detect_classify(
                model, processor, clip, part, cfg.detect_prompts, cfg.clip_classes,
                cfg.conf_threshold, device, dtype, cfg.clip_margin,
                cfg.mask_background, cfg.vote_tracks,
                state_device=cfg.state_device, clean_frac=cfg.clean_frac)
            for li, dets in pf.items():
                for d in dets:
                    d["track"] = f"c{ci}:{d['track']}"
                per_frame[start + li] = dets
            metas.append(m)
            _free(device)
        meta = {"chunks": len(chunks), "chunk_frames": size,
                "detect_prompt": next((m.get("detect_prompt") for m in metas
                                       if m.get("detect_prompt")), None),
                "classified": sum(m.get("classified", 0) for m in metas),
                "track_vote_reassignments": sum(
                    m.get("track_vote_reassignments", 0) for m in metas),
                "per_chunk": metas}
        prompt_used = meta.get("detect_prompt")
        tried = list(cfg.detect_prompts)
    else:
        per_frame, meta = run_sam3_multiclass(
            model, processor, frames, cfg.classes, cfg.conf_threshold, device, dtype,
            merge_iou=cfg.merge_iou, vote_tracks=cfg.vote_tracks)
        prompt_used = ", ".join(f"{k}={v}" for k, v in meta["prompts_used"].items() if v) or None
        tried = [a for _, _, al in cfg.classes for a in al]
    if prompt_used is None:
        log.warning("%s: no detections for any class -- writing empty labels", stem)

    res = ClipResult(clip=stem, prompt_used=prompt_used, prompts_tried=tried)
    res.meta = meta
    import cv2
    for idx, fp in enumerate(frames):
        name = f"{stem}_{idx:06d}"
        img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if img is None:
            continue
        h, w = img.shape[:2]
        cv2.imwrite(str(dirs["images"] / f"{name}.jpg"), img,
                    [int(cv2.IMWRITE_JPEG_QUALITY), cfg.jpeg_quality])
        dets = per_frame.get(idx, [])
        rows, kept = multiclass_to_yolo(dets, h, w, min_area_px=cfg.min_box_area_px)
        write_label_file(dirs["labels"] / f"{name}.txt", rows)
        res.n_frames += 1
        res.n_boxes += len(rows)
        res.track_ids.update(dets[i]["track"] for i in kept)
        for i in kept:
            res.per_class[dets[i]["class_name"]] = res.per_class.get(dets[i]["class_name"], 0) + 1
        res.per_frame[name] = {
            "frame_index": idx,
            "objects": [
                {"track": dets[i]["track"],
                 "class_id": int(dets[i]["class_id"]),
                 "class_name": dets[i]["class_name"],
                 "score": dets[i].get("score"),
                 "clip_p": dets[i].get("clip_p"),
                 "yolo": list(rows[r])}
                for r, i in enumerate(kept)
            ],
        }

    fps = probe_fps(video) / cfg.stride
    render_preview(frames, per_frame, dirs["previews"] / f"{stem}.mp4", fps=fps)
    if cfg.audit_frames:
        n = len(render_audit_frames(frames, per_frame, dirs["audit"], stem,
                                     min_area_px=cfg.min_box_area_px))
        log.info("  %d annotated frame(s) -> %s", n, dirs["audit"])
    if cfg.contact_sheets:
        sh = make_contact_sheets(frames, per_frame, dirs["sheets"], stem,
                                 cols=cfg.sheet_cols, rows=cfg.sheet_rows,
                                 min_area_px=cfg.min_box_area_px)
        log.info("  %d contact sheet(s) -> %s", len(sh), dirs["sheets"])

    # Written last: clip_is_done() keys off this file.
    (dirs["tracks"] / f"{stem}.json").write_text(json.dumps({
        "clip": stem, "source": str(video), "stride": cfg.stride,
        "prompt_used": prompt_used, "prompts_tried": tried,
        "conf_threshold": cfg.conf_threshold,
        "n_frames": res.n_frames, "n_boxes": res.n_boxes,
        "mode": cfg.mode,
        "classes": ({str(c): n for c, n, _ in cfg.clip_classes}
                    if cfg.mode == "detect_classify"
                    else {str(c): n for c, n, _ in cfg.classes}),
        "reconciliation": meta,
        "per_class_boxes": res.per_class,
        "track_ids": sorted(res.track_ids), "frames": res.per_frame,
    }, indent=1))

    shutil.rmtree(work, ignore_errors=True)
    log.info("%s: %d frames, %d boxes, %d track ids (prompt=%s)",
             stem, res.n_frames, res.n_boxes, len(res.track_ids), prompt_used)
    return res


def write_data_yaml(root: Path, names: Sequence[str] = tuple(CLASS_NAMES)) -> Path:
    """Ultralytics dataset descriptor. train and val both point at the single
    image folder -- split it before training rather than validating on train."""
    # run_all() calls this even when every clip failed, and process_clip() is
    # what normally creates the tree -- so do not assume it exists.
    Path(root).mkdir(parents=True, exist_ok=True)
    p = Path(root) / "data.yaml"
    lines = [f"path: {Path(root).resolve()}", "train: images", "val: images",
             f"nc: {len(names)}", "names:"]
    lines += [f"  {i}: {n}" for i, n in enumerate(names)]
    p.write_text("\n".join(lines) + "\n")
    return p


def run_all(cfg: Config, device: str = "cuda", dtype: str = "bfloat16",
            model=None, processor=None) -> list[ClipResult]:
    logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
    videos = sorted(Path(cfg.video_dir).glob(cfg.video_glob))
    if not videos:
        raise FileNotFoundError(f"no {cfg.video_glob} under {cfg.video_dir}")
    log.info("%d clip(s) in %s", len(videos), cfg.video_dir)
    if model is None or processor is None:
        model, processor = load_model(dtype=dtype)
    clip = None
    if cfg.mode == "detect_classify":
        log.info("loading CLIP (%s) for crop classification", cfg.clip_model)
        clip = load_clip(cfg.clip_model, device)
    results = []
    for v in videos:
        try:
            results.append(process_clip(v, cfg, model, processor, device, dtype,
                                        clip=clip))
        except Exception as e:  # noqa: BLE001 - one bad clip must not kill the batch
            log.exception("%s FAILED: %s", v.name, e)
    write_data_yaml(cfg.output_root)
    print_summary(results, cfg.output_root)
    return results


def print_summary(results: Sequence[ClipResult], root: Path) -> None:
    print("\n" + "=" * 76)
    print(f"{'clip':<24}{'frames':>7}{'boxes':>7}{'tracks':>7}"
          f"{'sailboat':>10}{'motorboat':>11}{'overlaps':>10}")
    print("-" * 76)
    for r in results:
        print(f"{r.clip[:23]:<24}{r.n_frames:>7}{r.n_boxes:>7}{len(r.track_ids):>7}"
              f"{r.per_class.get('sailboat', 0):>10}{r.per_class.get('motorboat', 0):>11}"
              f"{r.meta.get('cross_class_overlaps_dropped', 0):>10}")
    print("-" * 76)
    print(f"{'TOTAL':<24}{sum(r.n_frames for r in results):>7}"
          f"{sum(r.n_boxes for r in results):>7}{sum(len(r.track_ids) for r in results):>7}"
          f"{sum(r.per_class.get('sailboat', 0) for r in results):>10}"
          f"{sum(r.per_class.get('motorboat', 0) for r in results):>11}"
          f"{sum(r.meta.get('cross_class_overlaps_dropped', 0) for r in results):>10}")
    reass = sum(r.meta.get("track_vote_reassignments", 0) for r in results)
    if reass:
        print(f"\n{reass} detection(s) re-classed by per-track vote (a boat that "
              f"flickered between classes frame to frame).")
    empty = [r.clip for r in results if r.prompt_used is None]
    if empty:
        print(f"\n{len(empty)} clip(s) with NO detections: {', '.join(empty[:8])}"
              + (" ..." if len(empty) > 8 else ""))
    zero = sum(1 for r in results for f in r.per_frame.values() if not f["objects"]) \
        if any(r.per_frame for r in results) else 0
    if zero:
        print(f"{zero} frame(s) got ZERO boxes -- audit those first (red caption "
              f"bars in the sheets, '_n0' in the audit filenames). An unlabelled "
              f"boat trains the detector to call it background.")
    print(f"\naudit stills  -> {Path(root) / 'audit'}")
    print(f"contact sheets-> {Path(root) / 'audit_sheets'}")
    print(f"data.yaml -> {Path(root) / 'data.yaml'}")
    print("=" * 76)


# --------------------------------------------------------------------------- #
# 6. visual audit surface
# --------------------------------------------------------------------------- #
# Tracking stays exactly as above -- this only changes what you LOOK at. A
# preview .mp4 is good for spotting ID switches in motion but bad for judging
# individual boxes: you cannot pause a 6 fps clip on the frame you doubt. So
# also write the annotated frames as stills, and tile them into contact sheets
# so a whole clip is scannable at a glance.

def _as_det_list(det) -> list[dict]:
    """Accept the reconciled list-of-dicts, or the older single-class dict."""
    if isinstance(det, list):
        return det
    if not det:
        return []
    out, ids = [], det.get("object_ids") or []
    masks, scores = det.get("masks"), det.get("scores") or []
    for k, oid in enumerate(ids):
        if masks is None or k >= len(masks):
            continue
        out.append({"class_id": 0, "class_name": CLASS_NAMES[0],
                    "track": f"{CLASS_NAMES[0]}#{int(oid)}",
                    "score": float(scores[k]) if k < len(scores) else None,
                    "mask": masks[k]})
    return out


def draw_annotations(img: np.ndarray, det, draw_masks: bool = True,
                     thickness: int = 2, font_scale: float = 0.6) -> np.ndarray:
    """Draw boxes + persistent track IDs on a BGR image (returns a copy)."""
    import cv2

    out = img.copy()
    for d in _as_det_list(det):
        box = det_box(d)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        cid = int(d.get("class_id", 0))
        colour = CLASS_COLOURS.get(cid, _PALETTE[cid % len(_PALETTE)])
        if draw_masks and d.get("mask") is not None:
            m = np.asarray(d["mask"])
            if m.ndim == 3:
                m = m[0]
            m = m.astype(bool)
            if m.shape == out.shape[:2]:
                out[m] = (0.65 * out[m] + 0.35 * np.array(colour)).astype(np.uint8)
        cv2.rectangle(out, (x0, y0), (x1, y1), colour, thickness)
        sc = f" {d['score']:.2f}" if d.get("score") is not None else ""
        tid = str(d.get("track", "")).split("#")[-1]
        label = f"{d.get('class_name', cid)} {tid}{sc}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        cv2.rectangle(out, (x0, max(0, y0 - th - 6)), (x0 + tw + 4, y0), colour, -1)
        cv2.putText(out, label, (x0 + 2, max(th, y0 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def n_written_labels(det: dict, img_h: int, img_w: int, min_area_px: int = 0) -> int:
    """How many boxes this frame's LABEL FILE actually contains.

    Not len(object_ids): an object can be tracked but fully occluded on a given
    frame, so its mask is empty and no row is written. The audit caption has to
    agree with the label file or the "zero boxes" marker points at the wrong
    frames -- which are precisely the ones worth looking at.
    """
    rows, _ = multiclass_to_yolo(_as_det_list(det), img_h, img_w, min_area_px=min_area_px)
    return len(rows)


def render_audit_frames(frame_paths: Sequence[Path], per_frame: dict[int, dict],
                        dest: Path, clip_stem: str, quality: int = 90,
                        min_area_px: int = 0) -> list[Path]:
    """Annotated stills, one per extracted frame, named to match the labels."""
    import cv2

    dest.mkdir(parents=True, exist_ok=True)
    written = []
    for idx, fp in enumerate(frame_paths):
        img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if img is None:
            continue
        det = per_frame.get(idx, {})
        ann = draw_annotations(img, det)
        n = n_written_labels(det, img.shape[0], img.shape[1], min_area_px)
        # The count goes in the filename so a directory listing already tells you
        # which frames got zero boxes -- those are the ones worth looking at
        # first, because an unlabelled boat teaches the detector "background".
        p = dest / f"{clip_stem}_{idx:06d}_n{n}.jpg"
        cv2.imwrite(str(p), ann, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        written.append(p)
    return written


def make_contact_sheets(frame_paths: Sequence[Path], per_frame: dict[int, dict],
                        dest: Path, clip_stem: str, cols: int = 4, rows: int = 3,
                        cell_w: int = 480, quality: int = 88,
                        min_area_px: int = 0) -> list[Path]:
    """Tile annotated frames into grid JPEGs for fast scanning.

    Each cell is captioned with its frame index and box count, so when something
    looks wrong you know which label file to open.
    """
    import cv2

    dest.mkdir(parents=True, exist_ok=True)
    per_sheet = cols * rows
    sheets: list[Path] = []
    for s0 in range(0, len(frame_paths), per_sheet):
        chunk = list(enumerate(frame_paths))[s0:s0 + per_sheet]
        cells = []
        cell_h = None
        for idx, fp in chunk:
            img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
            if img is None:
                continue
            det = per_frame.get(idx, {})
            n = n_written_labels(det, img.shape[0], img.shape[1], min_area_px)
            ann = draw_annotations(img, det, thickness=3, font_scale=0.9)
            h, w = ann.shape[:2]
            ch = max(1, int(round(cell_w * h / w)))
            ann = cv2.resize(ann, (cell_w, ch), interpolation=cv2.INTER_AREA)
            cell_h = cell_h or ch
            if ch != cell_h:
                ann = cv2.resize(ann, (cell_w, cell_h), interpolation=cv2.INTER_AREA)
            bar = np.zeros((26, cell_w, 3), dtype=np.uint8)
            # Red caption bar when a frame has no boxes: a missed boat is the
            # expensive error, so make it the thing your eye catches.
            bar[:] = (0, 0, 120) if n == 0 else (40, 40, 40)
            cv2.putText(bar, f"f{idx}  {n} box{'' if n == 1 else 'es'}", (6, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            cells.append(np.vstack([bar, ann]))
        if not cells:
            continue
        ch, cw = cells[0].shape[:2]
        blank = np.full((ch, cw, 3), 24, dtype=np.uint8)
        while len(cells) < per_sheet:
            cells.append(blank)
        grid = np.vstack([np.hstack(cells[r * cols:(r + 1) * cols]) for r in range(rows)])
        p = dest / f"{clip_stem}_sheet{len(sheets):03d}.jpg"
        cv2.imwrite(str(p), grid, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        sheets.append(p)
    return sheets


# --------------------------------------------------------------------------- #
# 7. two-class labelling: sailboat vs motorboat
# --------------------------------------------------------------------------- #
# "boat" labels the racing dinghies, the RIB coach boats and the anchored
# cruiser all the same. Running "sailboat" and "motorboat" as SEPARATE passes
# gives two independent detection sets, which then have to be reconciled: the
# same hull can match both prompts, and a 420 under sail is a plausible
# "motorboat" to a concept model at 80 px.
#
# Why separate passes rather than one multi-prompt pass: a single pass is
# cheaper (shared vision features) and returns prompt_to_obj_ids, but the model
# decides for itself how to apportion objects between prompts, so a
# both-prompts-hit conflict may never surface and cannot be arbitrated. Two
# passes cost 2x inference and make the conflict explicit, which is the point.



def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    """IoU of two boolean masks."""
    a = np.asarray(a); b = np.asarray(b)
    if a.ndim == 3:
        a = a[0]
    if b.ndim == 3:
        b = b[0]
    a = a.astype(bool); b = b.astype(bool)
    if a.shape != b.shape:
        return 0.0
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def resolve_overlaps(dets: list[dict], iou_thr: float = 0.5) -> list[dict]:
    """Drop the lower-scoring detection when two CLASSES cover the same object.

    Only cross-class pairs are compared: two sailboats genuinely overlapping
    (common on a crowded start line) must both survive, and suppressing them
    would reintroduce the missed-boat failure that is the expensive one.

    Ties go to the earlier class id so the result does not depend on sort order.
    """
    keep = [True] * len(dets)
    order = sorted(range(len(dets)),
                   key=lambda i: (-float(dets[i].get("score") or 0.0),
                                  int(dets[i]["class_id"])))
    for ii, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[ii + 1:]:
            if not keep[j] or dets[i]["class_id"] == dets[j]["class_id"]:
                continue
            if mask_iou(dets[i]["mask"], dets[j]["mask"]) >= iou_thr:
                keep[j] = False
    return [d for d, k in zip(dets, keep) if k]


def vote_track_classes(per_frame: dict[int, list[dict]]) -> dict[str, int]:
    """One class per TRACK, by summed score across the clip.

    Resolving class per frame alone lets a boat flip between sailboat and
    motorboat as scores wobble, which puts contradictory labels on the same
    hull in consecutive frames -- label noise that a detector will happily
    learn. A boat does not change type mid-clip, so the track is the right unit.
    """
    tally: dict[str, dict[int, float]] = {}
    for dets in per_frame.values():
        for d in dets:
            t = d["track"]
            tally.setdefault(t, {})
            tally[t][d["class_id"]] = tally[t].get(d["class_id"], 0.0) + float(d.get("score") or 0.0)
    return {t: max(v.items(), key=lambda kv: (kv[1], -kv[0]))[0] for t, v in tally.items()}


def run_sam3_multiclass(model, processor, frame_paths: Sequence[Path],
                        class_prompts: Sequence[tuple[int, str, Sequence[str]]] = tuple(CLASS_PROMPTS),
                        conf_threshold: float = 0.5, device: str = "cuda",
                        dtype: str = "bfloat16", merge_iou: float = 0.5,
                        vote_tracks: bool = True,
                        show_progress_bar: bool = True) -> tuple[dict[int, list[dict]], dict]:
    """One tracked pass per class, then reconcile.

    Returns (per_frame, meta) where per_frame maps frame index -> list of
    {class_id, class_name, track, score, mask}. Track keys are namespaced per
    class ("sailboat#3"): the two passes are independent sessions whose object
    ids both start at 1 and would otherwise collide.
    """
    video = _frames_as_arrays(frame_paths)
    if video.size == 0:
        return {}, {"prompts_used": {}, "counts": {}}

    merged: dict[int, list[dict]] = {i: [] for i in range(len(frame_paths))}
    prompts_used: dict[str, str | None] = {}
    raw_counts: dict[str, int] = {}

    for cid, cname, aliases in class_prompts:
        used = None
        for prompt in aliases:
            got = _run_one_prompt(model, processor, video, prompt,
                                  conf_threshold, device, dtype, show_progress_bar)
            n = sum(len(v["object_ids"]) for v in got.values())
            log.info("  [%s] prompt %-18s -> %d detection(s)", cname, repr(prompt), n)
            if n > 0:
                used = prompt
                for fidx, det in got.items():
                    masks = det.get("masks")
                    for k, oid in enumerate(det.get("object_ids") or []):
                        if masks is None or k >= len(masks):
                            continue
                        merged.setdefault(fidx, []).append({
                            "class_id": cid, "class_name": cname,
                            "track": f"{cname}#{int(oid)}",
                            "score": float(det["scores"][k]) if k < len(det.get("scores") or []) else None,
                            "mask": masks[k],
                        })
                raw_counts[cname] = n
                break
        prompts_used[cname] = used
        if used is None:
            log.warning("  [%s] no detections from any of %s", cname, list(aliases))
            raw_counts[cname] = 0

    n_conflict = 0
    for fidx, dets in merged.items():
        before = len(dets)
        merged[fidx] = resolve_overlaps(dets, merge_iou)
        n_conflict += before - len(merged[fidx])

    n_reassigned = 0
    if vote_tracks:
        votes = vote_track_classes(merged)
        for dets in merged.values():
            for d in dets:
                win = votes.get(d["track"])
                if win is not None and win != d["class_id"]:
                    d["class_id"] = win
                    d["class_name"] = next((n for i, n, _ in class_prompts if i == win), str(win))
                    n_reassigned += 1

    meta = {"prompts_used": prompts_used, "raw_counts": raw_counts,
            "cross_class_overlaps_dropped": n_conflict,
            "track_vote_reassignments": n_reassigned,
            "merge_iou": merge_iou}
    log.info("  reconciled: %d cross-class overlap(s) dropped, %d det(s) re-classed by track vote",
             n_conflict, n_reassigned)
    return merged, meta


def is_edge_sliver(box, img_w: int, img_h: int, aspect: float = 4.0,
                   margin: int = 2) -> bool:
    """A tall thin box pinned to the left/right frame edge.

    147 of these in the dataset (1.1%), well separated from real boats: median
    30x725 px at aspect 18.5, against 89x119 at aspect 1.4 for everything else.
    Inspected rather than assumed, and they are two things, both unwanted:
      - most sit on EMPTY WATER at the frame edge -- pure false positives;
      - the 10 widest (up to 194x786) are the MAST AND RIGGING of a moored
        foreground yacht in the marina cutaway shots. A real boat, but a box
        of bare mast is not a useful boat label.
    A genuinely half-out-of-frame racing boat does not look like this: it keeps
    a hull, so its aspect stays near the 1.4 median rather than exceeding 4.
    """
    if box is None:
        return False
    x0, y0, x1, y1 = box
    w = max(1, x1 - x0 + 1)
    h = y1 - y0 + 1
    at_edge = x0 <= margin or x1 >= img_w - 1 - margin
    return at_edge and (h / w) > aspect


def det_box(d: dict) -> tuple[int, int, int, int] | None:
    """Box of a detection, from a cached box or from its mask."""
    if d.get("box") is not None:
        return tuple(d["box"])
    if d.get("mask") is not None:
        return mask_to_box(d["mask"])
    return None


def box_to_yolo(box, img_h: int, img_w: int, class_id: int = 0,
                min_area_px: int = 0):
    """One YOLO row from inclusive pixel bounds (same convention as masks_to_yolo)."""
    if box is None:
        return None
    x0, y0, x1, y1 = box
    bw, bh = (x1 - x0) + 1, (y1 - y0) + 1
    if bw * bh < min_area_px:
        return None
    return (int(class_id),
            _clip01((x0 + x1 + 1) / 2.0 / img_w), _clip01((y0 + y1 + 1) / 2.0 / img_h),
            _clip01(bw / img_w), _clip01(bh / img_h))


def multiclass_to_yolo(dets: Sequence[dict], img_h: int, img_w: int,
                       min_area_px: int = 0) -> tuple[list[tuple[int, float, float, float, float]], list[int]]:
    """YOLO rows for a frame's detections, each carrying its own class."""
    rows, kept = [], []
    for i, d in enumerate(dets):
        box = det_box(d)
        if is_edge_sliver(box, img_w, img_h):
            continue
        r = box_to_yolo(box, img_h, img_w, int(d.get("class_id", 0)), min_area_px)
        if r is not None:
            rows.append(r)
            kept.append(i)
    return rows, kept


# --------------------------------------------------------------------------- #
# 8. detect-then-classify: one SAM 3 pass + a CLIP head on the crop
# --------------------------------------------------------------------------- #
# Measured 2026-10-15 on 23 hand-boxed crops from this footage (14 sailboat,
# 8 motorboat, median box 107x155 px), CLIP ViT-L/14 zero-shot:
#
#   "sailboat" vs "powerboat"              AUC 1.000   acc 1.00
#   "sailing dinghy" vs "inflatable motorboat"  1.000        0.91
#   "sailboat" vs "motorboat"                   0.982        0.73
#
# Sailboats scored 0.846-0.994, motorboats 0.001-0.306: a 0.54 gap with nothing
# near the boundary. Note the word that matters -- "motorboat" RANKS almost as
# well but mis-thresholds, because CLIP leans toward "sail" in a sailing scene,
# so two RIBs came back 0.62 and 0.83. "powerboat" removes that bias. The class
# is still called motorboat; only the PHRASE is powerboat, which is why the two
# are separate fields below.
#
# This path exists because classifying a 107x155 crop is a much easier problem
# than asking a concept model to tell a 420 from a RIB at 80 px inside a 1008 px
# frame. It also halves inference (one tracked pass, not one per class) and
# makes the cross-class conflict rule unnecessary -- there is only one pass, so
# nothing can conflict.
#
# Caveats carried from that experiment: the crops were hand-drawn and therefore
# tight, real mask-derived crops are messier; and with a 25% context margin a
# neighbouring boat can intrude on a crowded start line (mask_background=True
# suppresses that, but was NOT what the numbers above were measured on).



def load_clip(model_id: str = "openai/clip-vit-large-patch14", device: str = "cuda"):
    """CLIP for crop classification. Not gated."""
    import torch
    from transformers import CLIPModel, CLIPProcessor
    m = CLIPModel.from_pretrained(model_id).to(device).eval()
    return {"model": m, "proc": CLIPProcessor.from_pretrained(model_id), "device": device}


def _clip_vec(out):
    """transformers 5.x returns BaseModelOutputWithPooling from get_*_features."""
    import torch
    t = out if torch.is_tensor(out) else (
        getattr(out, "image_embeds", None)
        if getattr(out, "image_embeds", None) is not None
        else getattr(out, "text_embeds", None)
        if getattr(out, "text_embeds", None) is not None
        else out.pooler_output)
    return t / t.norm(dim=-1, keepdim=True)


def crop_for_clip(img: np.ndarray, mask, margin: float = 0.25,
                  mask_background: bool = False, min_px: int = 8):
    """Crop a detection out of a BGR frame, with context margin.

    The margin is what the measurement above used: CLIP does better with a
    little water around the hull than with a hard-cropped blob.
    """
    mask = clean_mask(mask)
    box = mask_to_box(mask)
    if box is None:
        return None
    x0, y0, x1, y1 = box
    if (x1 - x0) < min_px or (y1 - y0) < min_px:
        return None
    H, W = img.shape[:2]
    mx, my = int((x1 - x0) * margin), int((y1 - y0) * margin)
    X0, Y0 = max(0, x0 - mx), max(0, y0 - my)
    X1, Y1 = min(W, x1 + mx + 1), min(H, y1 + my + 1)
    chip = img[Y0:Y1, X0:X1].copy()
    if mask_background:
        m = np.asarray(mask)
        if m.ndim == 3:
            m = m[0]
        m = m.astype(bool)[Y0:Y1, X0:X1]
        if m.shape == chip.shape[:2]:
            # Blend, not blank: a hard black cutout is far out of CLIP's
            # distribution and scored worse in spot checks than leaving context.
            chip[~m] = (0.35 * chip[~m] + 0.65 * np.array([128, 128, 128])).astype(np.uint8)
    return chip


def classify_crops(clip, frame_paths: Sequence[Path], per_frame: dict[int, list[dict]],
                   classes: Sequence[tuple[int, str, str]] = CLIP_CLASSES,
                   margin: float = 0.25, mask_background: bool = False,
                   batch: int = 64) -> int:
    """Assign class_id/class_name/clip_p to every detection, in place.

    Returns the number of detections classified. Crops are batched across the
    whole clip rather than per frame, because a frame holds only a handful of
    boats and the per-call overhead would dominate.
    """
    import cv2, torch
    from PIL import Image

    model, proc, dev = clip["model"], clip["proc"], clip["device"]
    phrases = [p for _, _, p in classes]
    with torch.no_grad():
        te = _clip_vec(model.get_text_features(
            **proc(text=list(phrases), return_tensors="pt", padding=True).to(dev)))

    chips, where = [], []
    for idx, fp in enumerate(frame_paths):
        dets = per_frame.get(idx) or []
        if not dets:
            continue
        img = cv2.imread(str(fp), cv2.IMREAD_COLOR)
        if img is None:
            continue
        for j, d in enumerate(dets):
            chip = crop_for_clip(img, d["mask"], margin, mask_background)
            if chip is None or chip.size == 0:
                continue
            chips.append(Image.fromarray(cv2.cvtColor(chip, cv2.COLOR_BGR2RGB)))
            where.append((idx, j))

    n = 0
    for s in range(0, len(chips), batch):
        part = chips[s:s + batch]
        with torch.no_grad():
            ie = _clip_vec(model.get_image_features(
                **proc(images=part, return_tensors="pt").to(dev)))
            probs = ((ie @ te.T) * 100).softmax(-1).cpu().numpy()
        for k, pr in enumerate(probs):
            idx, j = where[s + k]
            w = int(np.argmax(pr))
            cid, cname, _ = classes[w]
            d = per_frame[idx][j]
            d["class_id"], d["class_name"] = cid, cname
            d["clip_p"] = float(pr[w])
            d["clip_probs"] = {c[1]: float(v) for c, v in zip(classes, pr)}
            n += 1
    return n


def vote_track_classes_clip(per_frame: dict[int, list[dict]]) -> dict[str, int]:
    """One class per track by summed CLIP probability (same reasoning as the
    two-pass voter: a boat does not change type mid-clip)."""
    tally: dict[str, dict[int, float]] = {}
    for dets in per_frame.values():
        for d in dets:
            if "clip_probs" not in d:
                continue
            t = d["track"]
            tally.setdefault(t, {})
            for cid, cname, _ in CLIP_CLASSES:
                tally[t][cid] = tally[t].get(cid, 0.0) + d["clip_probs"].get(cname, 0.0)
    return {t: max(v.items(), key=lambda kv: (kv[1], -kv[0]))[0] for t, v in tally.items()}


def run_sam3_detect_classify(model, processor, clip, frame_paths: Sequence[Path],
                             detect_prompts: Sequence[str] = DETECT_PROMPTS,
                             classes: Sequence[tuple[int, str, str]] = CLIP_CLASSES,
                             conf_threshold: float = 0.5, device: str = "cuda",
                             dtype: str = "bfloat16", clip_margin: float = 0.25,
                             mask_background: bool = False, vote_tracks: bool = True,
                             show_progress_bar: bool = True,
                             state_device: str | None = None,
                             clean_frac: float = 0.10) -> tuple[dict[int, list[dict]], dict]:
    """ONE tracked SAM 3 pass for detection, then CLIP for the class."""
    video = _frames_as_arrays(frame_paths)
    if video.size == 0:
        return {}, {"detect_prompt": None}

    used, raw = None, {}
    per_frame: dict[int, list[dict]] = {i: [] for i in range(len(frame_paths))}
    for prompt in detect_prompts:
        got = _run_one_prompt(model, processor, video, prompt, conf_threshold,
                              device, dtype, show_progress_bar, state_device)
        n = sum(len(v["object_ids"]) for v in got.values())
        log.info("  detect prompt %-12s -> %d detection(s)", repr(prompt), n)
        if n > 0:
            used = prompt
            for fidx, det in got.items():
                masks = det.get("masks")
                for k, oid in enumerate(det.get("object_ids") or []):
                    if masks is None or k >= len(masks):
                        continue
                    per_frame.setdefault(fidx, []).append({
                        "class_id": 0, "class_name": classes[0][1],
                        "track": f"obj#{int(oid)}",
                        "score": float(det["scores"][k]) if k < len(det.get("scores") or []) else None,
                        "mask": masks[k]})
            raw = {"detections": n}
            break
    if used is None:
        log.warning("  no detections from any of %s", list(detect_prompts))
        return per_frame, {"detect_prompt": None, "classified": 0}

    # Split fused objects BEFORE classifying, so each boat gets its own class.
    n_split = 0
    for _f, _d in list(per_frame.items()):
        sp = split_components(_d, clean_frac)
        n_split += len(sp) - len(_d)
        per_frame[_f] = sp

    n_cls = classify_crops(clip, frame_paths, per_frame, classes,
                           clip_margin, mask_background)
    # Reduce to boxes and release the masks. A mask is a full-resolution
    # bool array per object per frame; retained for a whole clip that is
    # 591 frames x ~8 objects x 1080x1920 = ~9.8 GB, which silently OOM-killed
    # the process AFTER all chunks had solved -- chunking bounded the session
    # but not this. Everything downstream (YOLO rows, boxes, audit drawing)
    # needs only the box.
    for dets in per_frame.values():
        for d in dets:
            if d.get("mask") is not None:
                d["box"] = mask_to_box(clean_mask(d["mask"], clean_frac))
                d["mask"] = None
    n_re = 0
    if vote_tracks:
        votes = vote_track_classes_clip(per_frame)
        for dets in per_frame.values():
            for d in dets:
                w = votes.get(d["track"])
                if w is not None and w != d["class_id"]:
                    d["class_id"] = w
                    d["class_name"] = next(c[1] for c in classes if c[0] == w)
                    n_re += 1
    counts: dict[str, int] = {}
    for dets in per_frame.values():
        for d in dets:
            counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
    log.info("  classified %d crop(s) -> %s; %d re-classed by track vote",
             n_cls, counts, n_re)
    return per_frame, {"detect_prompt": used, "raw_counts": raw, "classified": n_cls,
                       "fused_objects_split": n_split,
                       "track_vote_reassignments": n_re, "class_counts": counts,
                       "clip_phrases": {c[1]: c[2] for c in classes}}
