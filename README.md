# Manufacturing Defect Detection

A visual-inspection station for a conveyor line: cardboard
parcels pass a fixed inspection zone on the belt and each one is
graded PASS / FAIL from its own pixels — a texture +
template-difference check for scratches, cracks and dents —
with a live per-item board, a defect-rate readout and a
timestamped event log. A missing product — an expected box slot
that stays empty while the line keeps running — is flagged as
MISSING. Classical OpenCV only: no learned model, no weights to
download. Distinct from factory-bottle-inspection (cap / fill /
label only): this one inspects the product's own surface.

## How a product is found

The camera looks at a fixed station on the belt, so the
inspection zone is a fixed rectangle over the belt (x 350–850,
y 280–600 in the 1280×720 frame). A product is a cardboard
face: bright tan in HSV (hue 8–35, saturation 25–150, value
≥ 130). The zone's tan coverage is measured 10 times a second.
It sits at 0.07–0.12 with an empty belt and 0.27–0.73 while a
box face fills the station (measured on the demo clip), so:

* an item starts when coverage crosses 0.25 upward;
* it is CONFIRMED when coverage has peaked at ≥ 0.45 (a real
  face filling the station, not a passing edge);
* it closes when coverage has stayed below 0.40 for 0.4 s
  (the face has slid out — or the gap between two nose-to-tail
  boxes, which dips to ~0.27 for ~0.5 s) or below 0.15 for
  1.0 s (belt empty).

## How a face is judged

While an item is confirmed, every check (10 Hz) runs the defect
finder on the zone crop (inset 8% so the zone edge and the next
box stay out). The crop is split into a 10 × 8 cell grid; for
each cell the Canny edge density and the local brightness
roughness (standard deviation of V in a 9×9 window — a dent
breaks the face's smooth surface, so its neighbourhood varies
sharply) are measured against the face's OWN medians: the
"golden" reference is each face's smooth baseline, not a fixed
pixel template, because the face slides through the zone and a
fixed template would flag every shift as a defect. A cell is
irregular on a hard edge-density spike (≥ 0.45 and ≥ 3× the
median), or on a softer spike (≥ 0.30) confirmed by roughness
(≥ 25 and ≥ 3× the median, capped at 60), or on roughness
alone (≥ 45 — a torn or creased surface varies wildly in
brightness even when its grooves merge into a band whose only
Canny edges are its outline; 45 sits above the noisiest clean
feature on the demo clip, the roller belt at 36, and below the
rendered defects at 49–85). Irregular cells are clustered
(8-connectivity); a cluster is thrown away when it touches the
top or bottom of the crop (the belt rollers at the bottom, the
box's top edge), when it is a near-full-height thin vertical
strip (the corner edge where the box's front face meets its
side face, or the conveyor's vertical post) or a
near-full-width one-row strip (the box's top flap seam), when
it has fewer than 2 cells, or when it is smaller than 0.1% of
the crop. Only cells that are mostly cardboard face (≥ 50% tan,
after a 15×15 closing that fills a defect's own dark strokes
back into the face) are measured at all, so the diagonal
conveyor rail, the belt rollers and a white shipping label (not
tan) never enter the measurement. What survives is a defect.
Its kind is read from the shape of its irregular pixels: a
long scrape spans ~5× as wide as tall, a compact dent ~1.3×.

A single hot check never fails a product. The verdict is taken
from the votes over the item's confirmed checks: FAIL when
defect checks are ≥ 8 and ≥ 50% of the confirmed checks
(~0.8 s of persistent defect — a one-frame glint never flags,
and a genuine scratch or dent is static on the face and holds
for the whole pass). The kind is taken from the clearest view
of the defect (largest area), not the last check.

A running median "golden" template is also kept: the
pixel-wise median of the best (max-coverage) face crops of the
last confirmed-clean items. Each item's template deviation
(mean absolute grey difference over the central half of its
best crop vs the template) is shown on the board as a rough
similarity readout. It is a diagnostic only and never decides
the verdict: on the demo clip two clean items read 12.1 grey
levels apart, while the same item 1 s apart reads 41.3 (the
face slides and its corner edge sweeps the crop), so the
template is too noisy to grade with — the cell finder is the
verdict.

A missing product is flagged retrospectively: when a new item
starts more than 1.5 s after the previous item closed (on the
demo clip one item closes and the next starts ~0.1 s later),
the empty slot is logged as MISSING. A loop reset or the end
of a run never counts — a gap only counts when a box does
arrive afterwards, proving the line was still running.

Honest framing: this is a texture-irregularity score on a plain
cardboard face, not a certified inspection. Printed text, a
shipping label, heavy tape or a crushed corner can read as a
defect, and a subtle dent on a dark or dirty face can be missed
entirely. A lone hairline scratch reads ~0.2 — the same as the
roller belt — and is honestly below this method's floor; what
the system flags is a visible scrape cluster. Every flag is a
CANDIDATE for a human inspector, never a certified inspection.

## Demo — real footage (the delivered demo)

Free-license Mixkit footage (video 20770, "Parcels on a
conveyor belt"): cardboard parcels riding a roller conveyor
toward the camera-left, panning camera following them. 8.03 s
clip at 1280×720, 30 fps, looped to 30 s (loop points 8.0 s,
16.1 s, 24.1 s, logged in the event log). Fresh for this build
under the 14 Nov fresh-video rule — never used by any earlier
project.

- 901 frames, 301 station checks, **12 items inspected: 12
  PASS, 0 FAIL, defect rate 0.0%, 0 missing-product slots**;
  27 events; template deviations 4.8–10.6.
- The clip contains no visibly defective box: the real demo
  honestly shows all boxes PASS, 0 defects. The scratch,
  dent and missing-product paths are verified in simulation
  only (below), stated plainly.
- Items are inspection episodes at the station, not a census:
  3 boxes pass per 8 s loop (the third only partly visible),
  and two boxes touching with no visible gap between them
  would merge into one episode. Item #12 has only 5
  confirmed checks — the 30 s run ended mid-pass, and it was
  closed with the votes it had (the minimum for a verdict).

## Simulation (internal logic check only — not the demo)

Rendered conveyor, same pipeline: 1,081 frames, 361 checks,
**6 items inspected: 4 PASS, 2 FAIL, defect rate 33.3%, 1
missing-product slot**; 13 events. Item #4 FAIL (SCRATCH),
25/25 defect checks, 14.7% of face; item #5 FAIL (DENT),
17/25 defect checks, 6.1% of face; the missing slot was
flagged when item #6 started 9.0 s after item #5 closed. The
simulation is judged through the same detection / pixel stream
— the zone coverage and the cell finder never see the
simulation's spawn schedule or defect list.

## Honest limits

- The demo clip contains no defective box: the real demo shows
  all boxes PASS; the SCRATCH, DENT and MISSING paths are
  verified in simulation only.
- Items are inspection episodes at a fixed station, not a
  census of boxes: boxes running nose-to-tail with no visible
  gap merge into one episode, and the per-pass count depends
  on the sampling phase (the second inter-box dip sits right
  at the close threshold — it split on every pass in the
  final build, 3 items per pass, after the close rule was
  shortened from 0.5 s to 0.4 s; see "Bugs found and fixed").
- The camera pans: this is a tracking shot, not a static
  camera. The station is fixed in frame coordinates, so the
  zone works because the boxes cross it; on a line where the
  camera moves differently the zone would need re-aiming.
- Thresholds were measured on front-lit plain cardboard in
  normal warehouse light. Dark, printed or heavily taped
  faces read differently, and a hairline scratch is below
  this method's floor (see above).
- The golden template is a rough similarity readout only
  (see above): it cannot grade, because the face slides.
- Speeds and timers are in video time; the clip is looped, so
  the same physical boxes are inspected up to four times.

## Run it

```bash
pip install -r requirements.txt
python manufacturing_defect_detection.py                 # file picker
python manufacturing_defect_detection.py --source pick
python manufacturing_defect_detection.py --source parcels.mp4
python manufacturing_defect_detection.py --source 0      # webcam
python manufacturing_defect_detection.py --simulate --max-seconds 36 --no-display
```

Press Q to quit. The video is written to `output.mp4`, the
timestamped event log to `output_events.log` and the final
counters to `output_summary.txt` next to it. `--loop` loops a
short source until `--max-seconds` is reached (the station
resets at each loop point, logged; the loop boundary never
counts as a missing slot).

## Bugs found and fixed during verification

1. **Items merged into one episode (the build's main bug):**
   the first simulation run inspected 2 items in 32 s — five
   boxes merged into a single 15 s episode — because the
   inter-box coverage dip only reached 0.50–0.54, never the
   0.40 close threshold. The sim boxes were spaced 3.0 s
   apart (a 220 px gap), while the real clip's measured
   inter-box gap is ~365 px (its coverage dips to 0.27).
   Fixed by spacing the sim boxes 4.0 s apart (~420 px gap,
   matching the real clip). Verified: 6 items, one per box.
2. **Defects did not flag (thresholds vs rendering):** the
   first scratch (a triple zigzag) peaked at 0.17–0.23 cell
   density and the first dent (48 random strokes) at 0.19 —
   both below the 0.30 soft floor, and below the 0.30 a clean
   face can reach (the roller belt). Three causes, all
   measured with frame-by-frame density/roughness grids: (a)
   grooves 4 px apart merge into a solid band whose only
   edges are its outline; (b) half the dent's strokes were
   bright, which Canny barely sees (~40 grey levels above
   the tan); (c) uniform-random strokes piled into one solid
   dark blob in the centre (no interior edges). Fixed with
   grooves 12 px apart, dark-only strokes on a jittered grid,
   and a roughness-only candidate rule (≥ 45, measured above
   the clean maximum of 36 and below the defects at 49–85).
   Verified: scratch 25/25 defect checks, dent 17/25.
3. **A defect's own dark strokes removed its cells from the
   face set:** the face test used the raw tan mask, so the
   densest defect cells dropped below 50% tan and were never
   candidates. The tan mask is now closed (15×15) before the
   face test — it fills 2–3 px strokes but cannot invent tan
   where there is none, so the belt and rail stay out.
4. **The defect kind flipped as the face slid:** the kind was
   taken from the last defect check, and a 114 px scrape
   measured 2.2× as wide as tall at one frame and 1.3× at
   another (the dent measured 1.3–1.9×), so the two kinds
   overlapped and the labels swapped. Fixed two ways: the
   scrape now spans most of the face (~5× as wide as tall,
   vs the dent's ~1.3×), and the kind is taken from the
   clearest view (largest defect area), not the last check.
   Verified: SCRATCH and DENT both correct on every sampled
   frame.
5. **The border rule clipped sliding defects:** a four-sided
   border rejection left only a ~0.3 s window in which a
   defect could ever flag, because the face slides and the
   defect is clipped by a side edge for most of its pass
   (the wide scrape flagged on 1 of 5 sampled checks).
   Only the top/bottom borders are rejected now — the belt
   lives at the bottom, the box's top edge at the top — and
   the left/right edges are left open. Verified on the real
   clip: still 0 defect votes on 12 clean items.
6. **Per-pass item count varied with the sampling phase:**
   the same boxes counted 2 on one loop pass and 3 on the
   next, because the second inter-box dip lasts ~0.5 s and
   the 10 Hz sampling phase shifts on each loop, so a 5-check
   close rule split the dip on some passes and not others.
   Shortened to 4 checks (0.4 s); a single box's coverage
   never dips below 0.40 for 4 checks mid-pass (its interior
   values stay ≥ 0.46). Verified: 3 items on every pass.
7. **Simulation defects were re-randomised every frame:** the
   first build drew each defect from a shared RNG on every
   frame, so the scratch/dent flickered instead of sitting
   still like a real defect. Defect geometry is now
   precomputed once per box at spawn time and stored on the
   box.

## Files

- `manufacturing_defect_detection.py` — the whole system
- `README.md`, `requirements.txt`, `.gitignore`
