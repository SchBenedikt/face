# High-recall face detection

This page documents the detection pipeline, its investigation findings, the
new configurable policies, SCRFD support, detected-but-unrecognized faces and
the missed-face recovery job. Detection is separated from identity
recognition: a valid face box is kept even when the face is too small or
blurry to produce a reliable embedding.

## What was limiting recall

The previous pipeline had these concrete bottlenecks:

- **Fixed confidence cutoff:** DeepFace detections below a hard-coded `0.65`
  confidence were dropped. Small, blurry or distant faces often score lower.
- **Fixed minimum size:** `MIN_FACE_SIZE = (30, 30)` was applied during
  detection and again while extracting embeddings. Face boxes between the
  experimental 8-32 px range were discarded even when the detector found them.
- **Tiled detection only on complete misses:** `tiled_detection = auto` ran
  tiles only when the full-frame pass returned no face AND the longest image
  side was at least 1024 px. A large foreground face therefore prevented any
  search for tiny background faces.
- **Single detector pass:** fallback detectors were tried only after the
  first configured backend found no accepted face; there was no selective
  second detector when another detector could recover a missed face.
- **Fixed tiling geometry:** tile size 768 px, 25% overlap and a 1024 px
  trigger were constants. There was no detector input-size control, no
  multi-scale factor and no selective upscaling for small images.
- **Aggressive discard on embedding failure:** if any detected face failed
  embedding, the whole image was marked failed and the caller kept old rows.
  Detected faces were not visible for manual naming.
- **Original images were not resized by the loader** (that part was already
  correct); the loss came from the detector cutoff, size filter and missing
  tiled passes, not from aggressive post-load resizing.

Structured diagnostics are now returned for each detection run: raw
candidates, confidence/size/bounds/geometry rejections, deduplicated count,
passes, tiles, detectors used, elapsed time, time-budget exhaustion and
embedding counts (`faces_detected`, `faces_embedded`, `faces_low_quality`,
`faces_unrecognized`, `embedding_failures`).

## Configurable detection policies

`face_core/detection_policy.py` validates every setting. Detection policy is
read from the active recognition profile, so the existing **Fast**,
**Balanced**, **Maximum Accuracy** and **Custom** profiles now also select
detector settings. **Custom** uses the persisted `detection_*` settings in
`settings.json`.

| Setting | Range / choices | Default | Meaning |
| --- | --- | --- | --- |
| `detection_min_confidence` | 0.05-0.95 | 0.50 | Minimum detector confidence (custom profile) |
| `detection_min_face_size` | 4-256 px | 20 | Minimum face side in source pixels (custom profile) |
| `detection_input_size` | 0 or 32-2048 | 0 | Resize longest detector side; 0 keeps original resolution |
| `detection_tile_size` | 256-2048 px | 768 | Tile size for tiled passes |
| `detection_tile_overlap` | 0.0-0.5 | 0.25 | Tile overlap ratio |
| `detection_min_tiled_image` | 0-8192 px | 768 | Smallest longest side considered for `auto` tiling |
| `detection_scales` | comma list, 0.5-2.5, max 4 | `1.0` | Multi-scale full-image passes |
| `detection_upscale` | `off`, `auto`, `1.5`, `2.0` | `auto` | Selective upscale when a small image has no face |
| `detection_max_passes` | 1-16 | 4 | Maximum detector pass groups (original, scale, tiled, upscaled, secondary) |
| `detection_time_budget_ms` | 500-120000 | 20000 | Per-image budget; unfinished passes stop |
| `detection_secondary_mode` | `off`, `on_miss`, `always` | `on_miss` | When to try the secondary detector |
| `detection_enhance` | `off`, `auto`, `always` | `off` | Non-generative difficult-face crop enhancement |
| `detection_fallback_detectors` | `off`, `on` | `off` | Opt-in dlib/Haar last-resort fallbacks (uncalibrated, off by default) |

`tiled_detection` remains a global override (`auto`, `off`, `always`). In
`auto`, tiling now runs on large images even when a large foreground face was
found, so small background faces are not hidden by foreground detections.

Built-in profiles use precision-first starting points: **Fast** uses 0.65
confidence and 30 px, **Balanced** 0.65 / 24 px and **Maximum Accuracy**
0.65 / 20 px. The lower 0.20-0.35 confidence and 8-19 px range is available
through **Custom** or the API but is **not** enabled by default; a missed face
is preferred over a wrong person.

On the WIDER validation cache (39,708 ground-truth faces), raising the
threshold from 0.55 to 0.65 improved precision from 0.9718 to 0.9895
(min size 0) or 0.9904 (min size 12), while recall fell from 0.4706 to 0.3964
(min size 0; 0.2772 with min size 24). On the 1,383-face Nextcloud benchmark,
1,381 main faces keep a score >= 0.65 (0.60: 1,382). These are measured
trade-offs, not a guarantee of zero false detections; review feedback remains
available for every uncertain group.

For RetinaFace, the engine calls the local RetinaFace model directly with the
policy confidence as threshold. DeepFace itself hard-codes a 0.9 threshold,
which dropped smaller or blurrier faces before our policy was applied.

### False-positive guard

Auto detection (`detector_backend=auto`) prefers **SCRFD** when its local ONNX
model is available and falls back to **RetinaFace** otherwise. MTCNN and
OpenCV Haar are tried only when explicitly selected as the primary backend or
as the secondary detector. Previously they ran automatically after RetinaFace
found nothing, which produced false faces on maps, charts, logos, icons,
screenshots and document pages. DeepFace's OpenCV confidence is derived from
raw cascade weights (false positives scored 0.94-0.98, higher than real
faces), so OpenCV detections are accepted only when both eye landmarks were
found inside the candidate box. Opt-in fallback detections report confidence
`0.0` instead of missing confidence, so they are filtered when `min_score` is
set. An unavailable SCRFD model is skipped and never silently replaced by
MTCNN or OpenCV. On a validation set of 45 non-face images (maps, charts,
logos, icons, screenshots, document pages), the new defaults produced 0 false
boxes instead of 9 (3 images) with the old pipeline.

In addition, every detection with five landmarks is checked for plausible
geometry before it is kept (`rejected_geometry` in diagnostics): extreme box
aspect ratio, non-finite landmarks, landmarks far outside the box, eye distance
or tilt that cannot be a face, and mouth/nose positions above or below the eyes
are rejected. Detections without five landmarks remain compatible. Faces cut
off by the image border keep the lenient behaviour because their extrapolated
landmarks may lie slightly outside the frame.

### Adaptive passes and deduplication

1. Original full-resolution pass (plus any configured scale factors).
2. Overlapping tiled pass on large images, with boxes and landmarks mapped
   back to original image coordinates.
3. Selective upscale when a smaller image still has no accepted face,
   including tiling of the upscaled view. `auto` uses 2x.
4. Optional secondary detector (`on_miss` or `always`). An unavailable SCRFD
   model is skipped; it is never silently replaced by MTCNN or OpenCV.
5. Opt-in dlib/Haar fallbacks (`fallback_detectors=True` or custom setting
   `detection_fallback_detectors=on`) only when no accepted face exists and
   fallbacks were explicitly enabled.

Adjacent boxes are not merged just for overlapping; duplicates require high
IoU or very high containment with similar size. Detector time/memory budgets
are enforced per image; `budget_exhausted` is reported in diagnostics.

### Important defaults and compatibility

Changing named profile settings can change which faces are detected. No
embedding model was changed; existing 512-dimensional vectors remain
compatible. Settings that change the pipeline identity (for example a fixed
detector backend or `tiled_detection`) still require re-indexing as before.
Review settings on your own data; detection confidence is not an identity
probability.

## SCRFD ONNX backend

`face_core/scrfd_detector.py` is a modular ONNX Runtime adapter. Weights are
**not bundled and not downloaded**. To enable SCRFD, place a locally obtained
SCRFD ONNX export (for example the `det_10g.onnx` from Buffalo_L, or
`scrfd_10g_bnkps.onnx` / `scrfd_2.5g_bnkps.onnx`) on disk and either set
`FACE_SCRFD_MODEL_PATH` or use a discovered cache path:

```bash
export FACE_SCRFD_MODEL_PATH=/path/to/scrfd_10g_bnkps.onnx
export FACE_SCRFD_INPUT_SIZE=640   # optional; default 640x640 for dynamic exports
```

Auto-discovery checks `FACE_SCRFD_MODEL_PATH`, `<data dir>/models[/buffalo_l]`,
`$INSIGHTFACE_HOME/models/buffalo_l`, `~/.insightface/models/buffalo_l` and
`~/.cache/recognize_backend/insightface/models/buffalo_l` for `det_10g.onnx`,
`scrfd_10g_bnkps.onnx`, `scrfd_2.5g_bnkps.onnx` or `scrfd_10g_gnkps.onnx`.

Then select `scrfd` as the detector backend or use it as the secondary
detector. On CPU it uses ONNX Runtime; CUDA is selected when available. The
adapter uses InsightFace-compatible preprocessing (aspect-preserving resize
into the top-left corner of a padded square, BGR→RGB, mean 127.5 / std 128),
decodes both grouped (3×score, 3×bbox, 3×kps) and interleaved standard
9-output layouts on the stride-8/16/32 anchor grids, applies NMS and maps
boxes/landmarks back to source pixels. Five-point landmarks are used to align
crops for embedding. Views whose longest side is ≤512 px use an adaptive
320 px detector input (unless a policy input size is set); static ONNX input
shapes are always respected and ignore overrides.

The Nextcloud integration configures SCRFD as primary detector and falls back
to RetinaFace only when the SCRFD model is unavailable. Without a discoverable
model (or when ONNX Runtime is missing), SCRFD reports `available: false` and
normal RetinaFace behavior stays active. See the InsightFace upstream license
and model terms before using or redistributing weights. The project does not
redistribute them.

## Detected but unrecognized faces

A valid detection is no longer discarded because embedding fails. The
pipeline uses distinct states:

- `detected` (box exists)
- `alignment_state`: `aligned`, `unknown` or `unavailable`
- `embedding_status`: `embedded`, `low_quality` or `unavailable`
- `recognition_state`: `unassigned`, `low_quality_embedding`,
  `recognition_unavailable` or manually confirmed via `manual_confirmed`

Low-quality embeddings are kept in the index with `embedding_trust = low` so
they stay searchable/reviewable, but they are excluded from trusted identity
prototypes and cannot drive automatic merges. Faces without a valid embedding
are stored in a separate SQLite metadata sidecar (`detected_faces.db` next to
the index), never as zero/invalid vectors in ChromaDB. They appear in the
face library with a warning badge and can be manually named through the UI,
SDK or REST API; their names count in person lists and name search. Deleting
biometric data clears the sidecar too.

The sidecar is privacy-relevant metadata and is covered by the local
biometric deletion action.

## Difficult-face preprocessing

`face_core/face_preprocessing.py` implements conservative helpers:
adaptive padding boxes, cubic resizing for tiny crops, LAB CLAHE for
dark/bright/low-contrast crops and a mild unsharp mask for blurry crops.
Enhancement is **off by default** (`detection_enhance = off`) until compared
on real verification benchmarks. There is no generative restoration or
super-resolution, and artificially reconstructed details are never used as
reliable identity evidence.

## Missed-face recovery in existing libraries

`face_core/detection_rescan_job.py` rescans already indexed images with the
current detection policy without clearing the index:

- **Preview** reports planned new detections, matched existing faces and
  diagnostics without writing.
- **Apply** adds only unmatched detections. Existing rows keep their face
  IDs, names, manual corrections and feedback; matched existing detections
  are preserved.
- New faces get a stable free face ID in the same image. If embedding
  succeeds, a normal vector row is added; otherwise a metadata-only detection
  is added to the sidecar.
- Progress, cancellation, checkpoints and resume are supported. Status is
  persisted to `detection_rescan_job.json`, checkpoint to
  `detection_rescan_checkpoint.json`.

CLI: `python scripts/rescan_detections.py --preview` (or `--apply`,
`--resume`, `--limit N`, `--status`, `--cancel`, `--profile custom`).

SDK: `FaceService.start_detection_rescan(...)`,
`detection_rescan_status()`, `cancel_detection_rescan()`,
`wait_detection_rescan()`, `reprocess_images(paths, preview=..., apply=...)`.
REST: `POST /detection/refine`, `GET /detection/refine/status`,
`POST /detection/refine/cancel`, `POST /images/reprocess`.

## Evaluation status and limits

`scripts/evaluate_wider_detection.py` now reports overall precision/recall/F1,
requested size buckets (`<10`, `10-20`, `20-32`, `32-64`, `>=64 px`), blur,
occlusion, pose and crowded-image breakdowns, and accepts detection policy
overrides (`--profile`, `--min-confidence`, `--min-face-size`, `--tiling`).
Average precision is not fabricated: confidence-based AP needs calibrated
detector scores across thresholds and is reported as `null`.

**No new WIDER FACE, CFP-FP, AgeDB, CALFW, CPLFW or real-photo benchmark
numbers are claimed here.** Those datasets require local authorized copies and
were not present in this environment. Run the evaluation scripts on your own
copies to compare the previous and new policies. The same is true for live
Immich or Nextcloud Recognize comparisons. Until those measurements exist,
treat low-confidence/tiny-face settings as experimental and review results
manually.

### Embedding dimensionality

The current supported encoders are 512-dimensional (Buffalo_L, ArcFace,
Facenet512) or 128-dimensional (SFace, engine/API only). No 256/768/1024-D
pretrained models are implemented, and dimensions are never padded or
projected to claim an improvement. A secondary model must use a separate
vector space and model-specific thresholds; it is not mixed into the primary
512-D index.
