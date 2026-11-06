"""Tests for the mask -> YOLO conversion. Run: python3 test_sam3_label.py"""
import numpy as np
from sam3_label import mask_to_box, masks_to_yolo, write_label_file


def test_synthetic_mask_normalised():
    """A known rectangle must come back as the exactly-right normalised box."""
    H, W = 100, 200
    m = np.zeros((H, W), dtype=bool)
    m[10:20, 20:40] = True          # rows 10..19, cols 20..39
    rows, kept = masks_to_yolo(m[None], H, W)
    assert kept == [0], kept
    cls, cx, cy, w, h = rows[0]
    # 20 px wide of 200 -> 0.10 ; 10 px tall of 100 -> 0.10
    # x spans 20..40 so the centre is 30/200 = 0.15
    # y spans 10..20 so the centre is 15/100 = 0.15
    assert cls == 0
    assert abs(cx - 0.15) < 1e-9, cx
    assert abs(cy - 0.15) < 1e-9, cy
    assert abs(w - 0.10) < 1e-9, w
    assert abs(h - 0.10) < 1e-9, h
    print("ok: synthetic mask normalises to (0.15, 0.15, 0.10, 0.10)")


def test_box_bounds_inclusive():
    m = np.zeros((10, 10), dtype=bool)
    m[2:5, 3:8] = True
    assert mask_to_box(m) == (3, 2, 7, 4)
    print("ok: mask_to_box returns inclusive bounds")


def test_full_frame_mask_is_unit_box():
    rows, _ = masks_to_yolo(np.ones((1, 50, 80), dtype=bool), 50, 80)
    cls, cx, cy, w, h = rows[0]
    assert (abs(cx - .5) < 1e-9 and abs(cy - .5) < 1e-9
            and abs(w - 1.) < 1e-9 and abs(h - 1.) < 1e-9), rows[0]
    print("ok: full-frame mask -> centred unit box")


def test_empty_and_occluded_masks_dropped():
    masks = np.zeros((3, 20, 20), dtype=bool)
    masks[0, 1:3, 1:3] = True       # real
    masks[2, 5:6, 5:6] = True       # 1 px
    rows, kept = masks_to_yolo(masks, 20, 20, min_area_px=2)
    assert kept == [0], kept        # index 1 empty, index 2 below min area
    assert len(rows) == 1
    print("ok: empty and sub-threshold masks dropped, indices stay traceable")


def test_no_masks_at_all():
    assert masks_to_yolo(None, 10, 10) == ([], [])
    assert masks_to_yolo(np.zeros((0, 10, 10), dtype=bool), 10, 10) == ([], [])
    print("ok: a frame with no objects yields no rows (no crash)")


def test_single_pixel_mask():
    m = np.zeros((10, 10), dtype=bool)
    m[5, 5] = True
    rows, _ = masks_to_yolo(m, 10, 10)
    _, cx, cy, w, h = rows[0]
    assert abs(w - 0.1) < 1e-9 and abs(h - 0.1) < 1e-9, (w, h)
    assert abs(cx - 0.55) < 1e-9 and abs(cy - 0.55) < 1e-9, (cx, cy)
    print("ok: 1x1 mask is one pixel wide, not zero")


def test_bfloat16_cuda_style_tensor():
    """postprocess_outputs can hand back a non-float32 torch tensor; numpy
    cannot view bfloat16, so the conversion must go through .float()."""
    try:
        import torch
    except ImportError:
        print("skip: torch not installed")
        return
    t = torch.zeros((1, 40, 60), dtype=torch.bfloat16)
    t[0, 10:20, 15:35] = 1
    rows, kept = masks_to_yolo(t, 40, 60)
    assert kept == [0]
    _, cx, cy, w, h = rows[0]
    assert abs(w - 20 / 60) < 1e-6 and abs(h - 10 / 40) < 1e-6, (w, h)
    print("ok: bfloat16 tensor masks convert correctly")


def test_label_file_roundtrip(tmp=None):
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "f.txt"
        n = write_label_file(p, [(0, .5, .5, .25, .25), (0, .1, .2, .3, .4)])
        assert n == 2
        lines = p.read_text().strip().splitlines()
        assert lines[0] == "0 0.500000 0.500000 0.250000 0.250000", lines[0]
        # empty frame -> empty file that still exists
        q = pathlib.Path(d) / "empty.txt"
        assert write_label_file(q, []) == 0
        assert q.exists() and q.read_text() == ""
    print("ok: label files written in YOLO format; empty frame -> empty file")


if __name__ == "__main__":
    for fn in [test_synthetic_mask_normalised, test_box_bounds_inclusive,
               test_full_frame_mask_is_unit_box, test_empty_and_occluded_masks_dropped,
               test_no_masks_at_all, test_single_pixel_mask,
               test_bfloat16_cuda_style_tensor, test_label_file_roundtrip]:
        fn()
    print("\nall tests passed")
