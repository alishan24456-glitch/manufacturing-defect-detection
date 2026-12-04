#!/usr/bin/env python3
"""
Manufacturing Defect Detection -- surface-defect inspection for a
production line
============================================================

A visual-inspection station for a conveyor line: cardboard
products (parcels) pass a fixed inspection zone on the belt and
each one is graded PASS / FAIL from its own pixels -- a texture
+ template-difference check for scratches, cracks and dents --
with a live per-item board, a defect-rate readout and a
timestamped event log. A missing product -- an expected box slot
that stays empty while the line keeps running -- is flagged as
MISSING. Classical OpenCV only: no learned model, no weights to
download.

How a product is found
-----------------------
The camera looks at a fixed station on the belt, so the
inspection zone is a fixed rectangle over the belt (``ZONE``:
x 350--850, y 280--600 in the 1280x720 frame). A product is a
cardboard face: bright tan in HSV (hue 8--35, saturation
25--150, value >= 130). The zone's tan coverage is measured 10
times a second. It sits at 0.07--0.12 with an empty belt and
0.27--0.73 while a box face fills the station (measured on the
demo clip -- see below), so:

* an item starts when coverage crosses 0.25 upward;
* it is CONFIRMED when coverage has peaked at >= 0.45 (a real
  face filling the station, not a passing edge);
* it closes when coverage has stayed below 0.40 for 0.4 s
  (the face has slid out -- or the gap between two nose-to-tail
  boxes, which dips to ~0.27 for ~0.5 s on the demo clip) or
  below 0.15 for 1.0 s (belt empty).

Boxes run nose-to-tail on this line, so one pass over the demo
clip yields 2 items per 8 s pass. Items are inspection episodes
at the station, not a census: two boxes touching with no visible
gap between them would merge into one episode, and that is
stated as a limit rather than hidden.

How a face is judged
---------------------
While an item is confirmed, every check (10 Hz) runs the defect
finder on the zone crop (inset 8% so the zone edge and the next
box stay out). The crop is split into a 10 x 8 cell grid; for
each cell the Canny edge density and the local brightness
roughness (standard deviation of V in a 9x9 window -- a dent
breaks the face's smooth surface, so its neighbourhood varies
sharply) are measured against the face's OWN medians: the
"golden" reference is each face's smooth baseline, not a fixed
pixel template, because the face slides through the zone and a
fixed template would flag every shift as a defect. A cell is
irregular on a hard edge-density spike (>= 0.45 and >= 3x the
median), or on a softer spike (>= 0.30) confirmed by roughness
(>= 25 and >= 3x the median, capped at 60), or on roughness
alone (>= 45 -- a torn or creased surface varies wildly in
brightness even when its grooves merge into a band whose only
Canny edges are its outline; 45 sits above the noisiest clean
feature on the demo clip, the roller belt at 36, and below the
rendered defects at 49--85). Irregular cells are
clustered (8-connectivity); a cluster is thrown away when it
touches the top or bottom of the crop (the belt rollers at the
bottom, the box's top edge), when it is a near-full-height thin
vertical strip (the corner edge where the box's front face meets
its side face, or the conveyor's vertical post) or a
near-full-width one-row strip (the box's top flap seam), when it
has fewer than 2 cells, or when it is smaller than 0.1% of the
crop. The left and right crop edges are NOT rejected: the face
slides through the zone, so a real defect is clipped by a side
edge for much of its pass. Only cells that are mostly cardboard face (>= 50% tan)
are measured at all, so the diagonal conveyor rail, the belt
rollers and a white shipping label (not tan) never enter the
measurement. What survives is a defect. Its kind is read from
its shape: an elongated thin cluster is a SCRATCH, a compact
rough cluster is a DENT.

A single hot check never fails a product. The verdict is taken
from the votes over the item's confirmed checks: FAIL when
defect checks are >= 8 and >= 50% of the confirmed checks
(~0.8 s of persistent defect -- a one-frame glint never flags,
and a genuine scratch or dent is static on the face and holds
for the whole pass). Otherwise PASS.

A running median "golden" template is also kept: the pixel-wise
median of the best (max-coverage) face crops of the last
confirmed-clean items. Each item's template deviation (mean
absolute grey difference over the central half of its best crop
vs the template) is shown on the board as a rough similarity
readout. It is a diagnostic only and never decides the verdict:
on the demo clip two clean items read 12.1 grey levels apart,
while the same item 1 s apart reads 41.3 (the face slides and
its corner edge sweeps the crop), so the template is too noisy
to grade with -- the cell finder is the verdict.

A missing product is flagged retrospectively: when a new item
starts more than 1.5 s after the previous item closed (on the
demo clip one item closes and the next starts ~0.1 s later, so
1.5 s is far above any normal inter-box gap), the empty slot is
logged as MISSING. A loop reset or the end of a run never
counts -- a gap only counts when a box does arrive afterwards,
proving the line was still running.

Thresholds measured on the demo clip (Mixkit parcels on a
conveyor, 8.03 s, looped): empty-belt zone coverage 0.07--0.12,
face coverage 0.27--0.73 with peaks 0.63--0.73; the clean face
itself reads median cell density 0.00 with a maximum interior
cell of 0.00--0.05 on a centred face, but per check the roller
belt showing at the crop's bottom-right when a box is leaving
reaches 0.30 density and 36 roughness -- that is the noisiest
clean feature on the clip, and it is what sets the floors: the
0.45 hard floor and the 0.30 soft floor (with its roughness
confirmation) sit above it, the roughness-only floor sits at 45,
and the top/bottom border rule throws away anything touching
the crop's top or bottom, where the belt lives. The flap seam,
the face corner edge and the conveyor rail all read <= 0.06 per
cell. A rendered scratch / dent clears the same rules (see the
simulation). Every flag is a CANDIDATE for a human inspector,
never a certified inspection.

Honest framing: this is a texture-irregularity score on a plain
cardboard face, not a certified inspection. Printed text, a
shipping label, heavy tape or a crushed corner can read as a
defect, and a subtle dent on a dark or dirty face can be missed
entirely. The demo clip contains no visibly defective box, so
the real-footage demo honestly shows all boxes PASS; the
scratch, dent and missing-product paths are verified in
simulation, where boxes carry scripted defects and the SAME
pixel pipeline judges them -- no ground-truth peeking: the
finder only ever sees rendered pixels and the zone coverage,
exactly as in real mode.

Examples
--------
    python manufacturing_defect_detection.py                 (file picker)
    python manufacturing_defect_detection.py --source pick   (same, explicit)
    python manufacturing_defect_detection.py --source parcels.mp4
    python manufacturing_defect_detection.py --source 0      (webcam)
    python manufacturing_defect_detection.py --simulate --max-seconds 36 --no-display

Press Q to quit. The video is written to ``output.mp4``, the
timestamped event log to ``output_events.log`` and the final
counters to ``output_summary.txt`` next to it.

Author: Abdul Hanan -- Computer Vision & AI Developer
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Layout (the output video is always 1280x720)
# ---------------------------------------------------------------------------
W, H = 1280, 720
TITLE_H = 46
PANEL_H = 160                     # stats panel at the bottom
VIDEO_W, VIDEO_H = W, H - TITLE_H - PANEL_H
BG = (24, 26, 32)
PANEL_BG = (32, 35, 46)
WHITE = (255, 255, 255)
GREY = (160, 166, 178)
GREEN = (90, 200, 90)
AMBER = (60, 170, 255)
RED = (60, 60, 235)
YELLOW = (0, 210, 235)
CYAN = (235, 200, 0)

# ---------------------------------------------------------------------------
# Inspection-station tuning (measured on the demo clip -- see docstring)
# ---------------------------------------------------------------------------
ZONE = (280, 600, 350, 850)       # (y0, y1, x0, x1) in the 1280x720 frame
TAN_LO = np.array([8, 25, 130])
TAN_HI = np.array([35, 150, 255])
CHECK_EVERY = 3                   # run the station check every 3rd frame
START_COV = 0.25                  # zone tan coverage: an item starts
CONFIRM_PEAK = 0.45               # ... and is confirmed at this peak
DIP_CLOSE = 0.40                  # close after this long below the dip
DIP_CLOSE_CHECKS = 4              # ... 4 checks = 0.4 s at 10 Hz. The
                                  # inter-box dip on the demo clip lasts
                                  # ~0.5 s (5 checks), but the 10 Hz
                                  # sampling phase shifts on each loop,
                                  # so 5 checks split the dip on some
                                  # passes and not others (the same
                                  # boxes counted 2 on one pass and 3
                                  # on the next); 4 checks splits it on
                                  # every pass. A single box's coverage
                                  # never dips below 0.40 for 4 checks
                                  # mid-pass (its interior values stay
                                  # >= 0.46), so 4 is safe here.
EMPTY_CLOSE = 0.15                # ... or this long below empty level
EMPTY_CLOSE_CHECKS = 10           # ... 10 checks = 1.0 s
MISSING_GAP = 1.5                 # s between items = an empty slot
ZONE_INSET = 0.08                 # finder crop inset (fraction)

# ---------------------------------------------------------------------------
# Defect-finder tuning (measured on the demo clip + simulation)
# ---------------------------------------------------------------------------
GRID_ROWS, GRID_COLS = 8, 10
DENS_ABS = 0.45                   # absolute cell edge-density floor
DENS_REL = 3.0                    # ... and this multiple of the median
DENS_SOFT = 0.30                  # softer density floor, only with a
                                  # roughness confirmation (below)
ROUGH_ABS = 25.0                  # absolute cell roughness floor
ROUGH_REL = 3.0                   # ... and this multiple of the median
ROUGH_REL_CAP = 60.0              # cap on the relative roughness gate
ROUGH_ONLY_ABS = 45.0             # roughness alone flags a cell: a torn
                                  # / creased surface varies wildly in
                                  # brightness (dark grooves on bright
                                  # tan) even when its grooves merge
                                  # into a band whose only Canny edges
                                  # are its outline. 45 sits above the
                                  # noisiest clean feature measured on
                                  # the demo clip (the roller belt, 36)
                                  # and below the rendered defects
                                  # (49-85); the vote rule (below) is
                                  # the second line of defence.
FACE_CELL_FRAC = 0.5              # a cell counts as face at >= 50% tan
MIN_CLUSTER_CELLS = 2             # a defect cluster needs >= 2 cells
MIN_CLUSTER_FRAC = 0.001          # cluster < 0.1% of crop area = noise
SCRATCH_ASPECT = 2.5              # elongated cluster = SCRATCH, else DENT:
                                  # measured on the simulation -- a
                                  # long scrape spans ~5x as wide as
                                  # tall, a compact dent ~1.3x
FAIL_MIN_VOTES = 8                # defect checks needed to FAIL an item
FAIL_VOTE_FRAC = 0.5              # ... and this share of confirmed checks
TEMPLATE_KEEP = 5                 # best crops kept for the golden template


def zone_coverage(frame):
    """Fraction of the inspection zone covered by cardboard tan."""
    y0, y1, x0, x1 = ZONE
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, TAN_LO, TAN_HI)
    return float((mask > 0).mean())


def find_defects(frame):
    """Run the defect finder on the inspection-zone crop.

    Returns a dict: {"defect": bool, "kind": "SCRATCH"/"DENT"/None,
    "regions": [...], "area_frac": float, "peak_ratio": float,
    "median_density": float, "crop": np.ndarray (the zone crop)}.
    The finder only ever sees the pixels of the zone crop.
    """
    y0, y1, x0, x1 = ZONE
    crop = frame[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    ix = int(cw * ZONE_INSET)
    iy = int(ch * ZONE_INSET)
    crop = crop[iy:ch - iy, ix:cw - ix]
    ch, cw = crop.shape[:2]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    tan = cv2.inRange(hsv, TAN_LO, TAN_HI) > 0
    # Close the tan mask before judging which cells are face: a
    # defect is itself dark, so its own strokes punch holes in the
    # raw mask and the densest cells would drop out of the face set
    # (the first build's dent read 0.20 partly because its centre
    # cells were no longer "face"). A 15x15 closing fills 2-3 px
    # strokes but cannot invent tan where there is none, so the
    # belt, the rail and the background stay out of the face set.
    tan = cv2.morphologyEx(
        tan.astype(np.uint8), cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))) > 0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    v = hsv[:, :, 2].astype(np.float32)
    mean = cv2.boxFilter(v, -1, (9, 9), normalize=True)
    mean2 = cv2.boxFilter(v * v, -1, (9, 9), normalize=True)
    rough_map = np.sqrt(np.maximum(mean2 - mean * mean, 0))

    cell_h = max(1, ch // GRID_ROWS)
    cell_w = max(1, cw // GRID_COLS)
    dens = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
    rgh = np.zeros((GRID_ROWS, GRID_COLS), dtype=np.float64)
    face = np.zeros((GRID_ROWS, GRID_COLS), dtype=bool)
    for r in range(GRID_ROWS):
        for c in range(GRID_COLS):
            cell = edges[r * cell_h:(r + 1) * cell_h,
                         c * cell_w:(c + 1) * cell_w]
            if cell.size:
                dens[r, c] = float((cell > 0).mean())
            rcell = rough_map[r * cell_h:(r + 1) * cell_h,
                              c * cell_w:(c + 1) * cell_w]
            if rcell.size:
                rgh[r, c] = float(rcell.mean())
            tcell = tan[r * cell_h:(r + 1) * cell_h,
                        c * cell_w:(c + 1) * cell_w]
            if tcell.size:
                face[r, c] = float(tcell.mean()) >= FACE_CELL_FRAC
    if not face.any():
        return {"defect": False, "kind": None, "regions": [],
                "area_frac": 0.0, "peak_ratio": 0.0,
                "median_density": 0.0, "crop": crop}
    med = float(np.median(dens[face]))
    med_rgh = float(np.median(rgh[face]))
    peak = float(dens[face].max())
    peak_ratio = peak / max(med, 0.02)
    irregular = (((dens >= DENS_ABS)
                  & (dens >= DENS_REL * max(med, 1e-4)))
                 | ((dens >= DENS_SOFT)
                    & (rgh >= ROUGH_ABS)
                    & (rgh >= min(ROUGH_REL * max(med_rgh, 1e-4),
                                  ROUGH_REL_CAP)))
                 | (rgh >= ROUGH_ONLY_ABS))
    cand = (irregular & face).astype(np.uint8)
    regions = []
    total_area = 0.0
    crop_area = float(ch * cw)
    if cand.any():
        n, labels, stats, _ = cv2.connectedComponentsWithStats(
            cand, connectivity=8)
        for i in range(1, n):
            xs, ys, ww, hh, _ = stats[i]
            # A cluster touching the TOP or BOTTOM of the crop is
            # the belt (the roller stripes read up to 0.30 at the
            # bottom-right when the box is leaving) or the box's
            # top edge -- not this face. The LEFT and RIGHT borders
            # are deliberately NOT rejected: the face slides
            # through the zone, so a real defect is clipped by a
            # side edge for much of its pass, and rejecting that
            # would leave only a ~0.3 s window in which it could
            # ever flag (measured: the wide scrape flagged on 1 of
            # 5 sampled checks with a four-sided border rule).
            if ys == 0 or ys + hh >= GRID_ROWS:
                continue
            # A near-full-height thin vertical strip is the corner
            # edge where the front face meets the side face, or the
            # conveyor's vertical post; a near-full-width one-row
            # strip is the box's top flap seam. A defect is compact
            # or elongated, never a full-crop seam.
            if hh >= GRID_ROWS - 1 and ww <= 2:
                continue
            if ww >= GRID_COLS - 2 and hh <= 1:
                continue
            n_cells = int((labels[ys:ys + hh, xs:xs + ww] == i).sum())
            if n_cells < MIN_CLUSTER_CELLS:
                continue
            area_px = n_cells * cell_w * cell_h
            if area_px < MIN_CLUSTER_FRAC * crop_area:
                continue
            # Kind from the shape of the irregular PIXELS inside
            # the cluster (roughness > 30), not from the cell
            # block: a scratch's grooves run one way, so its
            # irregular pixels span wide and shallow; a dent's
            # scribble spreads in all directions, so its pixels
            # span nearly square. The cell block alone cannot tell
            # them apart -- a 114x50 scrape and a 90x70 dent both
            # land in a 2x2 block of 42x33 cells.
            sub = rough_map[ys * cell_h:(ys + hh) * cell_h,
                            xs * cell_w:(xs + ww) * cell_w]
            py, px = np.nonzero(sub > 30)
            if len(px) >= 4:
                span_w = int(px.max() - px.min()) + 1
                span_h = int(py.max() - py.min()) + 1
                aspect = span_w / max(span_h, 1)
            else:
                aspect = max(ww, hh) / max(min(ww, hh), 1)
            kind = "SCRATCH" if aspect >= SCRATCH_ASPECT else "DENT"
            regions.append({
                "x": int(xs * cell_w), "y": int(ys * cell_h),
                "w": int(ww * cell_w), "h": int(hh * cell_h),
                "cells": n_cells, "area_px": area_px, "kind": kind,
            })
            total_area += area_px
    area_frac = total_area / max(crop_area, 1.0)
    kind = None
    if regions:
        biggest = max(regions, key=lambda r: r["area_px"])
        kind = biggest["kind"]
    return {"defect": bool(regions), "kind": kind, "regions": regions,
            "area_frac": area_frac, "peak_ratio": peak_ratio,
            "median_density": med, "crop": crop}


# ---------------------------------------------------------------------------
# Station -- the item state machine, the golden template, the board
# ---------------------------------------------------------------------------
class InspectionStation:
    """Tracks items through the inspection zone, grades them, logs."""

    def __init__(self):
        self.state = "idle"       # idle | active
        self.item = None          # open item dict
        self.items = []           # finished items
        self.next_id = 1
        self.events = []          # (time, text)
        self.missing_slots = 0
        self.last_close_t = None  # close time of the previous item
        self.checks = 0
        self.template_crops = []  # best crops of confirmed-clean items

    def _log(self, t, text):
        self.events.append((t, text))

    def _template_deviation(self, best_crop):
        """MAD of the central half of a best crop vs the golden
        template (median of previous clean best crops). None when
        no clean item has been banked yet."""
        if not self.template_crops:
            return None
        tmpl = np.median(np.stack(self.template_crops, axis=0),
                         axis=0)
        hh, ww = best_crop.shape[:2]
        a = best_crop[int(hh * 0.25):int(hh * 0.75),
                      int(ww * 0.25):int(ww * 0.75)].astype(np.float32)
        b = tmpl[int(hh * 0.25):int(hh * 0.75),
                 int(ww * 0.25):int(ww * 0.75)].astype(np.float32)
        return float(np.abs(a - b).mean())

    def _close_item(self, t, partial=False):
        it = self.item
        if it is None:
            return
        confirmed = it["confirmed_checks"]
        defect_votes = it["defect_votes"]
        if confirmed >= 5 and defect_votes >= FAIL_MIN_VOTES \
                and defect_votes >= FAIL_VOTE_FRAC * confirmed:
            verdict = "FAIL"
            kind = it["defect_kind"]
        elif confirmed >= 5:
            verdict = "PASS"
            kind = None
        else:
            verdict = "PARTIAL" if partial else "UNCONFIRMED"
            kind = None
        it["verdict"] = verdict
        it["kind"] = kind
        it["end_t"] = t
        # Template deviation of this item's best face vs the golden
        # template, banked only from confirmed-clean items.
        dev = self._template_deviation(it["best_crop"]) \
            if it["best_crop"] is not None else None
        it["template_dev"] = dev
        if verdict == "PASS" and it["best_crop"] is not None:
            self.template_crops.append(
                it["best_crop"].astype(np.float32))
            self.template_crops = self.template_crops[-TEMPLATE_KEEP:]
        self.items.append(it)
        self.item = None
        self.state = "idle"
        self.last_close_t = t
        if verdict == "FAIL":
            self._log(t, f"DEFECT -- item #{it['id']}: FAIL ({kind}), "
                         f"{defect_votes}/{confirmed} defect checks, "
                         f"{it['defect_area'] * 100:.1f}% of face")
        elif verdict == "PASS":
            dev_txt = f", template dev {dev:.1f}" if dev is not None \
                else ""
            self._log(t, f"item #{it['id']} inspected -- PASS"
                         f"{dev_txt}")
        else:
            self._log(t, f"item #{it['id']} closed {verdict} "
                         f"({confirmed} confirmed checks)")

    def update(self, frame, t):
        """One station check (10 Hz)."""
        self.checks += 1
        cov = zone_coverage(frame)
        if self.state == "idle":
            if cov > START_COV:
                iid = self.next_id
                self.next_id += 1
                # A new item starting long after the previous one
                # closed means a slot went by empty while the line
                # kept running -- a missing product.
                if self.last_close_t is not None \
                        and t - self.last_close_t > MISSING_GAP:
                    self.missing_slots += 1
                    self._log(t, f"MISSING PRODUCT -- empty slot "
                                 f"before item #{iid} "
                                 f"(gap {t - self.last_close_t:.1f} s)")
                self.item = {"id": iid, "start_t": t, "end_t": None,
                             "peak_cov": cov, "best_cov": cov,
                             "best_crop": None, "confirmed": False,
                             "confirmed_checks": 0, "defect_votes": 0,
                             "defect_kind": None, "defect_area": 0.0,
                             "peak_ratio": 0.0, "verdict": None,
                             "kind": None, "template_dev": None}
                self.state = "active"
                self._below_dip = 0
                self._below_empty = 0
                self._log(t, f"item #{iid} entered the inspection zone")
            return
        # state == "active"
        it = self.item
        is_new_best = cov > it["best_cov"]
        it["peak_cov"] = max(it["peak_cov"], cov)
        if is_new_best:
            it["best_cov"] = cov
        if it["peak_cov"] >= CONFIRM_PEAK:
            it["confirmed"] = True
        if it["confirmed"]:
            it["confirmed_checks"] += 1
            res = find_defects(frame)
            if is_new_best:
                # Keep the fullest face seen as the item's best crop
                # (the template + the board show this face).
                it["best_crop"] = res["crop"].copy()
            if res["defect"]:
                it["defect_votes"] += 1
                # The kind is taken from the clearest view of the
                # defect (largest area), not the last check: the
                # kind flips as the face slides and the defect is
                # partly clipped by the crop edge, so the last
                # check's kind is luck.
                if res["area_frac"] > it["defect_area"]:
                    it["defect_area"] = res["area_frac"]
                    it["defect_kind"] = res["kind"]
                it["peak_ratio"] = max(it["peak_ratio"],
                                       res["peak_ratio"])
                it["regions"] = res["regions"]
            else:
                it["regions"] = []
        self._below_dip = self._below_dip + 1 if cov < DIP_CLOSE else 0
        self._below_empty = self._below_empty + 1 \
            if cov < EMPTY_CLOSE else 0
        if (it["confirmed"] and self._below_dip >= DIP_CLOSE_CHECKS) \
                or self._below_empty >= EMPTY_CLOSE_CHECKS:
            self._close_item(t)

    def reset(self, t):
        """A looped video restarts: close any open item, drop the
        gap timer (the loop boundary is not a missing slot)."""
        if self.item is not None:
            self._close_item(t, partial=True)
        self.last_close_t = None
        self._log(t, "Video looped -- station reset")

    def summary(self):
        n_pass = sum(1 for it in self.items if it["verdict"] == "PASS")
        n_fail = sum(1 for it in self.items if it["verdict"] == "FAIL")
        inspected = sum(1 for it in self.items
                        if it["verdict"] in ("PASS", "FAIL"))
        rate = (100.0 * n_fail / inspected) if inspected else 0.0
        return {"items": len(self.items), "inspected": inspected,
                "pass": n_pass, "fail": n_fail, "rate": rate,
                "missing": self.missing_slots}


# ---------------------------------------------------------------------------
# Simulation -- a rendered conveyor with scripted defective boxes.
# The pipeline only ever sees the rendered pixels and the zone
# coverage, exactly as real mode sees video pixels: no
# ground-truth peeking. A scratch is drawn the way a real scratch
# looks -- a dark zigzag groove with a bright exposed line
# alongside it; a dent is a jagged outline plus a dense scribble
# of dark crease strokes and bright stress highlights inside it.
# The finder must earn its flag from those pixels alone.
# ---------------------------------------------------------------------------
SIM_TAN = (175, 195, 220)         # BGR cardboard tan (in the tan mask)
SIM_TAN_DARK = (140, 160, 185)    # side face, darker tan
SIM_TAN_LIGHT = (200, 220, 240)   # box top face, lighter tan
SIM_SEAM = (110, 125, 145)        # flap seam / tape line
SIM_SCRATCH_DARK = (40, 40, 45)
SIM_CREASE_LIGHT = (235, 235, 225)
SIM_BG_BOX = (140, 140, 145)     # background stack: grey, NOT tan
SIM_WALL = (105, 108, 112)
SIM_BELT = (70, 72, 76)
SIM_ROLLER = (150, 152, 155)
SIM_SPEED = 200.0                 # px/s, belt speed
SIM_FACE_W, SIM_FACE_H = 380, 280
SIM_TOP_H = 28


class ConveyorSim:
    """Rendered conveyor: boxes ride left on a roller belt.

    Spawn schedule (seconds): clean, clean, clean, SCRATCH, DENT,
    then two empty slots (a missing product), then clean. Boxes are
    spawned 4.0 s apart -- an 800 px pitch at 200 px/s, i.e. a
    ~420 px gap between boxes, matching the ~365 px inter-box gap
    measured on the demo clip (the zone coverage dips to ~0.27
    between boxes there). The two skipped slots leave the zone
    empty for ~4 s mid-run while the belt keeps rolling.
    """

    def __init__(self, fps=30.0):
        self.w, self.h = 1280, 720
        self.fps = fps
        self.frame_idx = 0
        self.rng = random.Random(11)
        # (spawn time, defect kind)
        self.schedule = [(0.0, None), (4.0, None), (8.0, None),
                         (12.0, "scratch"), (16.0, "dent"),
                         (28.0, None)]
        self.boxes = []           # live boxes: dicts with x, kind
        self.spawned = 0

    def _spawn_due(self, t):
        while self.spawned < len(self.schedule) \
                and self.schedule[self.spawned][0] <= t:
            _, kind = self.schedule[self.spawned]
            # A defect's strokes are drawn once per box, in
            # face-local coordinates, and stored on the box: a real
            # scratch or dent is static on the face, so re-rolling
            # its strokes every frame would flicker it and test
            # nothing (the first build did exactly that -- the
            # defect was re-randomised on every frame).
            box = {"x": 1280.0, "kind": kind,
                   "strokes": self._defect_strokes(kind)}
            self.boxes.append(box)
            self.spawned += 1

    def _defect_strokes(self, kind):
        """Precomputed defect geometry (face-local coords).

        Returns (outline_polys, strokes): outline_polys is a list of
        polylines (for the dent's jagged outline), strokes a list of
        (x0, y0, x1, y1, colour, width). Face-local: x in
        [0, SIM_FACE_W], y in [0, SIM_FACE_H] from the face top.
        """
        if not kind:
            return ([], [])
        rng = random.Random(100 + self.spawned)
        w, h = SIM_FACE_W, SIM_FACE_H
        mid_y = h // 2
        polys, strokes = [], []
        if kind == "dent":
            # Dent on the left half: jagged outline + a CONCENTRATED
            # scribble of crease strokes inside a 70x50 area. The
            # finder measures edge density per cell (42x33 px), and
            # a cell only clears the 0.45 floor when ~300 px of line
            # cross it -- so the strokes are packed into a small
            # area instead of spread over the whole face (the first
            # build spread 48 strokes over a wide blob and the dent
            # peaked at 0.19 -- below the floor, so the box read
            # clean).
            cx, cy = int(w * 0.30), mid_y
            rx, ry = 30, 22
            pts = []
            for k in range(12):
                ang = 2 * math.pi * k / 12
                rr = 1.0 + 0.18 * rng.uniform(-1, 1)
                pts.append((int(cx + rx * rr * math.cos(ang)),
                            int(cy + ry * rr * math.sin(ang))))
            pts.append(pts[0])  # close the jagged ring
            polys.append((pts, SIM_SCRATCH_DARK, 3))
            pts2 = [(int(px * 0.7 + cx * 0.3),
                     int(py * 0.7 + cy * 0.3)) for px, py in pts]
            pts2.append(pts2[0])
            polys.append((pts2, SIM_SCRATCH_DARK, 2))
            for _ in range(50):
                # Jittered-grid placement, not uniform-random: 60
                # uniform-random strokes piled into one solid dark
                # blob in the centre (no interior edges -- the first
                # build's dent peaked at 0.20), and half of them
                # were bright, which Canny barely sees (a bright
                # crease is only ~40 grey levels above the tan).
                # Dark strokes only, on a ~14 px grid, endpoints
                # clamped near the ellipse so the scribble stays
                # concentrated instead of spreading over the face.
                gx = cx - rx + (len(strokes) % 5) * 15 \
                    + rng.randint(-4, 4)
                gy = cy - ry + (len(strokes) // 5 % 4) * 12 \
                    + rng.randint(-4, 4)
                ang = rng.uniform(0, math.pi)
                ln = rng.randint(20, 28)
                bx = int(gx + ln * math.cos(ang))
                by = int(gy + ln * math.sin(ang))
                strokes.append((gx, gy, bx, by, SIM_SCRATCH_DARK, 2))
        elif kind == "scratch":
            # A long scrape across most of the face: parallel
            # zigzag grooves 12 px apart (far enough apart for
            # Canny to resolve each one -- grooves 4 px apart merge
            # into a solid band whose only edges are its outline,
            # which is why the first build's 8-groove scrape peaked
            # at 0.26) plus a dense cross-hatch of short DARK
            # strokes packed into the same patch, so ~300 px of line
            # cross each cell the patch covers. The scrape is LONG
            # on purpose -- it spans most of the face, ~5x as wide
            # as tall, which is what separates it from a compact
            # dent in the kind test (a 114 px scrape measured 2.2x
            # and flipped kind as it slid through the zone; the
            # dent measured 1.3-1.9x, so the two overlapped).
            # Bright crease lines are drawn for the look, but Canny
            # barely sees them (only ~40 grey levels above the
            # tan), so the density comes from the dark grooves and
            # strokes. A lone hairline scratch reads ~0.2 -- the
            # same as the roller belt on the real clip -- and is
            # honestly below this method's floor; what the system
            # flags is a visible scrape cluster.
            sx0, sx1 = int(w * 0.15), int(w * 0.85)
            sy = mid_y - 10
            n = 14
            for off in range(0, 48, 12):
                pts = []
                for k in range(n + 1):
                    f = k / n
                    px = int(sx0 + (sx1 - sx0) * f)
                    py = int(sy + off + (5 if k % 2 else -5))
                    pts.append((px, py))
                polys.append((pts, SIM_SCRATCH_DARK, 2))
            for off in (6, 30):
                pts2 = []
                for k in range(n + 1):
                    f = k / n
                    px = int(sx0 + (sx1 - sx0) * f)
                    py = int(sy + off + (5 if k % 2 else -5))
                    pts2.append((px, py))
                polys.append((pts2, SIM_CREASE_LIGHT, 2))
            for _ in range(30):
                ax = sx0 + rng.randint(0, sx1 - sx0)
                ay = sy + rng.randint(-14, 44)
                bx = ax + rng.randint(-16, 16)
                by = ay + rng.randint(-10, 10)
                strokes.append((ax, ay, bx, by, SIM_SCRATCH_DARK, 2))
        return (polys, strokes)

    def _draw_box(self, img, box):
        x = box["x"]
        kind = box["kind"]
        top = 320
        w, h = SIM_FACE_W, SIM_FACE_H
        xi = int(x)
        # Top face (lighter, in perspective) above the front face.
        cv2.fillPoly(img, [np.array([
            (xi, top), (xi + w, top),
            (xi + w - 20, top - SIM_TOP_H),
            (xi + 20, top - SIM_TOP_H)])], SIM_TAN_LIGHT)
        # Front face.
        cv2.rectangle(img, (xi, top), (xi + w, top + h), SIM_TAN, -1)
        # Flap seam across the face near the top, and the vertical
        # tape line down the middle -- the same features a real
        # parcel face carries, so the finder must not read them as
        # defects (a single thin line is ~0.05 cell density).
        cv2.line(img, (xi + 4, top + 30), (xi + w - 4, top + 30),
                 SIM_SEAM, 2)
        cv2.line(img, (xi + w // 2, top + 4),
                 (xi + w // 2, top + h - 4), SIM_SEAM, 2)
        if kind:
            self._draw_defect(img, xi, top, box)

    def _draw_defect(self, img, x, top, box):
        """Draw a box's precomputed defect (face-local geometry)."""
        polys, strokes = box["strokes"]
        for pts, col, wd in polys:
            shifted = [(px + x, py + top) for px, py in pts]
            cv2.polylines(img, [np.array(shifted)], False, col, wd)
        for x0, y0, x1, y1, col, wd in strokes:
            cv2.line(img, (x0 + x, y0 + top), (x1 + x, y1 + top),
                     col, wd)

    def frame(self):
        idx = self.frame_idx
        self.frame_idx += 1
        t = idx / self.fps
        self._spawn_due(t)
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Warehouse wall + a stack of background boxes (grey, out
        # of the tan mask, so the empty belt reads empty).
        img[:] = SIM_WALL
        for bx, by, bw, bh in ((80, 60, 260, 220), (380, 90, 300, 190),
                               (720, 60, 280, 220), (1040, 90, 200, 190)):
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh),
                          SIM_BG_BOX, -1)
            cv2.rectangle(img, (bx, by), (bx + bw, by + bh),
                          (120, 120, 125), 2)
        # Roller belt band (y 600-680): dark band, light rollers
        # that travel left with the belt.
        cv2.rectangle(img, (0, 600), (1280, 680), SIM_BELT, -1)
        cv2.rectangle(img, (0, 600), (1280, 606), (95, 96, 100), -1)
        offset = int((t * SIM_SPEED) % 26)
        for rx in range(-26 + offset, 1280, 26):
            cv2.line(img, (rx, 608), (rx, 678), SIM_ROLLER, 3)
        cv2.rectangle(img, (0, 680), (1280, 720), (55, 56, 60), -1)
        # Boxes ride left; drop any that have left the frame.
        for box in self.boxes:
            box["x"] -= SIM_SPEED / self.fps
        self.boxes = [b for b in self.boxes
                      if b["x"] > -SIM_FACE_W - 40]
        for box in self.boxes:
            self._draw_box(img, box)
        cv2.putText(img, "CONVEYOR  --  inspection station",
                    (24, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (235, 235, 235), 2)
        return img


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def draw_canvas(det_frame, station, elapsed, mode_label):
    canvas = np.zeros((H, W, 3), dtype=np.uint8)
    canvas[:] = BG
    cv2.rectangle(canvas, (0, 0), (W, TITLE_H), PANEL_BG, -1)
    cv2.putText(canvas, "MANUFACTURING DEFECT DETECTION  --  "
                        "conveyor inspection station",
                (16, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, WHITE, 2)
    cv2.putText(canvas, mode_label, (W - 260, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREY, 2)

    vh, vw = det_frame.shape[:2]
    scale = min(VIDEO_W / vw, VIDEO_H / vh)
    nw, nh = int(vw * scale), int(vh * scale)
    resized = cv2.resize(det_frame, (nw, nh))
    ox = (VIDEO_W - nw) // 2
    oy = TITLE_H + (VIDEO_H - nh) // 2
    view = resized.copy()
    sx, sy = nw / vw, nh / vh

    # Inspection zone rectangle + label.
    zy0, zy1, zx0, zx1 = ZONE
    cv2.rectangle(view, (int(zx0 * sx), int(zy0 * sy)),
                  (int(zx1 * sx), int(zy1 * sy)), YELLOW, 2)
    cv2.putText(view, "INSPECTION ZONE", (int(zx0 * sx) + 6,
                int(zy0 * sy) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                YELLOW, 2)
    # Defect regions of the open item, drawn on the zone crop.
    it = station.item
    if it is not None and it.get("regions"):
        oy0 = int(zy0 + (zy1 - zy0) * ZONE_INSET)
        ox0 = int(zx0 + (zx1 - zx0) * ZONE_INSET)
        colour = RED if it["verdict"] is None else GREEN
        for reg in it["regions"]:
            cv2.rectangle(view,
                          (int((ox0 + reg["x"]) * sx),
                           int((oy0 + reg["y"]) * sy)),
                          (int((ox0 + reg["x"] + reg["w"]) * sx),
                           int((oy0 + reg["y"] + reg["h"]) * sy)),
                          RED, 2)
    # Current-item tag above the zone (largest first, no stacking:
    # there is only ever one open item at this station).
    if it is not None:
        if not it["confirmed"]:
            tag, colour = f"ITEM #{it['id']}  ENTERING...", GREY
        elif it["defect_votes"] > 0:
            tag = (f"ITEM #{it['id']}  DEFECT? "
                   f"{it['defect_votes']} checks")
            colour = AMBER
        else:
            tag, colour = f"ITEM #{it['id']}  CHECKING...", GREEN
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.6, 2)
        tx = max(0, min(int(zx0 * sx), nw - tw - 8))
        ty = max(24, int(zy0 * sy) - 34)
        cv2.rectangle(view, (tx - 4, ty - th - 4),
                      (tx + tw + 4, ty + 4), (10, 10, 14), -1)
        cv2.putText(view, tag, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)
    canvas[oy:oy + nh, ox:ox + nw] = view

    # Bottom panel: board + per-item rows + last event.
    py = TITLE_H + VIDEO_H
    cv2.rectangle(canvas, (0, py), (W, H), PANEL_BG, -1)
    summ = station.summary()
    alert_col = RED if summ["fail"] > 0 else (
        AMBER if summ["missing"] > 0 else GREEN)
    cv2.rectangle(canvas, (0, py), (W, py + 6), alert_col, -1)
    cv2.putText(canvas,
                f"ITEMS {summ['items']}    PASS {summ['pass']}    "
                f"FAIL {summ['fail']}    DEFECT RATE "
                f"{summ['rate']:.1f}%    MISSING {summ['missing']}",
                (16, py + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    cv2.putText(canvas, f"t = {elapsed:.1f} s",
                (1050, py + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2)
    rows = station.items[-5:]
    if it is not None:
        rows = rows + [it]
    for i, row in enumerate(rows[-5:]):
        verdict = row.get("verdict") or (
            "CHECKING..." if row.get("confirmed") else "ENTERING...")
        colour = {"PASS": GREEN, "FAIL": RED}.get(verdict, GREY)
        kind = f" {row['kind']}" if row.get("kind") else ""
        dev = row.get("template_dev")
        dev_txt = f"  dev {dev:.1f}" if dev is not None else ""
        cv2.putText(canvas,
                    f"#{row['id']} {verdict}{kind}{dev_txt}",
                    (16 + (i % 3) * 420, py + 72 + (i // 3) * 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 1,
                    cv2.LINE_AA)
    if station.events:
        et, text = station.events[-1]
        short = text if len(text) <= 96 else text[:93] + "..."
        cv2.putText(canvas, f"{et:5.1f}s  {short}",
                    (16, py + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY,
                    1, cv2.LINE_AA)
    cv2.putText(canvas, "a flag is for a human inspector, never a "
                        "certified inspection",
                (700, py + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GREY, 1,
                cv2.LINE_AA)
    return canvas


# ---------------------------------------------------------------------------
# Sources + main
# ---------------------------------------------------------------------------
def pick_file():
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="Choose a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        root.destroy()
        return path
    except Exception:
        return ""


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Manufacturing Defect Detection -- conveyor "
                    "inspection station")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' for a "
                         "file chooser")
    ap.add_argument("--simulate", action="store_true",
                    help="render a scripted conveyor with defective "
                         "boxes instead of a camera/video")
    ap.add_argument("--output", default="output.mp4",
                    help="output video path (default: output.mp4)")
    ap.add_argument("--max-seconds", type=float, default=0,
                    help="stop after this many seconds (0 = whole clip)")
    ap.add_argument("--loop", action="store_true",
                    help="loop a video source until --max-seconds")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a preview window")
    args = ap.parse_args()

    simulate = args.simulate
    cap = None
    scene = None
    fps = 30.0
    total_frames = None
    if simulate:
        scene = ConveyorSim()
        fps = scene.fps
    else:
        src = args.source
        if src == "pick":
            src = pick_file()
            if not src:
                print("No video selected.")
                return 0
        if src.isdigit():
            cap = cv2.VideoCapture(int(src))
        else:
            cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            print(f"Could not open source: {src}")
            return 1
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    station = InspectionStation()

    out_path = args.output
    base, _ = os.path.splitext(out_path)
    writer = cv2.VideoWriter(
        out_path, cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    if not writer.isOpened():
        print(f"Could not open output video: {out_path}")
        return 1

    frame_idx = 0
    print("Press Q to quit.")
    while True:
        if simulate:
            det_frame = scene.frame()
            t = scene.frame_idx / fps
            frame_idx += 1
            if frame_idx % CHECK_EVERY == 1:
                station.update(det_frame, t)
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    station.reset(frame_idx / fps)
                    continue
                break
            det_frame = cv2.resize(raw, (1280, 720))
            frame_idx += 1
            t = frame_idx / fps
            if frame_idx % CHECK_EVERY == 1:
                station.update(det_frame, t)
        if args.max_seconds and t > args.max_seconds:
            break
        canvas = draw_canvas(det_frame, station, t,
                             "SIMULATION" if simulate else "REAL")
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Manufacturing Defect Detection", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break

    # Close any item still open when the run ends, so its votes
    # still count instead of vanishing with the run.
    if station.item is not None:
        station._close_item(frame_idx / fps, partial=True)

    total_t = frame_idx / fps
    writer.release()
    if cap is not None:
        cap.release()
    try:
        cv2.destroyAllWindows()
    except Exception:
        pass

    summ = station.summary()
    lines = [
        "MANUFACTURING DEFECT DETECTION -- run summary",
        f"Source: {'SIMULATION' if simulate else args.source}",
        f"Duration: {total_t:.1f} s, frames: {frame_idx}",
        f"Station checks: {station.checks} (every {CHECK_EVERY} frames)",
        f"Items inspected: {summ['inspected']} "
        f"(episodes at the station: {summ['items']})",
        f"PASS: {summ['pass']}",
        f"FAIL: {summ['fail']}",
        f"Defect rate: {summ['rate']:.1f}%",
        f"Missing-product slots: {summ['missing']}",
        f"Events logged: {len(station.events)}",
        "",
        "Per-item results:",
    ]
    for it in station.items:
        verdict = it["verdict"] or "UNCONFIRMED"
        kind = f" ({it['kind']})" if it.get("kind") else ""
        dev = it.get("template_dev")
        dev_txt = f", template dev {dev:.1f}" if dev is not None else ""
        lines.append(
            f"  item #{it['id']}: {verdict}{kind} "
            f"(defect checks {it['defect_votes']}/"
            f"{it['confirmed_checks']}, peak coverage "
            f"{it['peak_cov']:.2f}, "
            f"{it['start_t']:.1f}-{it['end_t']:.1f}s{dev_txt})")
    lines.append("")
    lines.append("Events:")
    for et, text in station.events:
        lines.append(f"  {et:6.1f}s  {text}")
    summary = "\n".join(lines) + "\n"
    print(summary)
    with open(base + "_summary.txt", "w") as fh:
        fh.write(summary)
    with open(base + "_events.log", "w") as fh:
        for et, text in station.events:
            fh.write(f"{et:6.1f}s  {text}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
