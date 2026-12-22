# Face recognition models

`face_core/model_registry.py` is the single source of truth for supported
face embedding models. Each entry defines the embedding contract,
preprocessing, calibrated starting thresholds and licensing notes.

| Model id | DeepFace name | Dimensions | Input | Normalization | Search threshold | Grouping threshold | UI selector |
| --- | --- | ---: | --- | --- | ---: | ---: | --- |
| `buffalo_l` | `Buffalo_L` | 512 | 112 x 112 | `base` | 0.40 | 0.43 | yes (default; 0.45 active with Maximum Accuracy) |
| `arcface` | `ArcFace` | 512 | 112 x 112 | `base` | 0.40 | 0.55 | yes |
| `facenet512` | `Facenet512` | 512 | 160 x 160 | `base` | 0.60 | 0.60 | no (engine/API only) |
| `sface` | `SFace` | 128 | 112 x 112 | `base` | 0.60 | 0.60 | no (engine/API only) |

All models use aligned crops. The default detector profile `auto` prefers
the local `scrfd` ONNX backend (auto-discovered from the model cache, or set
`FACE_SCRFD_MODEL_PATH`; weights are not bundled) and falls back to
RetinaFace when SCRFD is unavailable. MTCNN and OpenCV are available only
when selected explicitly (or as a configured secondary detector). Settings
can choose a fixed DeepFace detector backend (`retinaface`, `mtcnn`, `opencv`,
`yunet`, `centerface`, `ssd`) or `scrfd`. A fixed backend changes the
pipeline identity and requires reindexing. The engine looks up the
normalization per model from the registry; it never hard-codes one
normalization for every model. See [DETECTION.md](DETECTION.md) for detection
policies, profiles, diagnostics and SCRFD setup.

Small-face tiled detection is enabled with the setting `tiled_detection`:
- `auto` (default) adds overlapping tiles on large images (default trigger
  768 px, configurable), even when a large foreground face was already found;
- `always` adds tiled detections on smaller images too;
- `off` disables tiling.

Detections from overlapping tiles are merged by validated box overlap while
preserving nearby distinct faces. The mode is part of the pipeline identity,
so switching it requires reprocessing. Detection confidence, minimum size,
tile geometry, multi-scale factors, upscaling, pass/time budgets and
selective secondary detection are configurable through profiles and the
Custom detection settings.

## Local weight checksums

**Settings** can record a local SHA-256 manifest of downloaded model weight
files in `${FACE_DATA_DIR}/model_weights_sha256.json` and later verify it.
The check reports changed, missing and newly added files. It is a local
integrity baseline (first-use trust); it does not verify upstream release
signatures and does not download model files. Set `FACE_MODEL_WEIGHTS_DIR` to
check a folder other than the default `~/.deepface/weights`.

## Model notes

- **Buffalo_L** is the default. It is strong on frontal portraits. The CFP
  frontal-profile diagnostic shows limited profile recall at 0.40; changing
  the threshold or model is a user decision, not silently applied.
- **ArcFace** found more profile pairs in the CFP diagnostic but also more
  false accepts. It therefore uses a stricter grouping threshold (0.55).
- **Facenet512** has search measurements on LFW, but its grouping threshold
  is not calibrated yet. It remains available through the engine/API and is
  not shown in the Settings selector until grouping is measured.
- **SFace** is a 128-dimensional ONNX model supported by the installed
  DeepFace backend. On the synthetic demo set it reached retrieval Top-1
  100%, verification EER 6.3% (threshold 0.509) and grouping F1 1.0 at 0.60.
  It has no external dataset validation yet, so it is engine/API only. The
  pipeline version and metadata now use the registry dimension (128), so
  SFace indexes cannot mix with 512-dimensional model indexes.
- AntelopeV2, Buffalo_M, Buffalo_S, AdaFace, MagFace and ElasticFace are not
  registered because their weights are not bundled with the installed
  DeepFace backend and were not evaluated here. Adding one requires a
  registry entry with measured thresholds first. Other DeepFace models
  (GhostFaceNet, VGGFace, OpenFace, DeepID, Facenet) were not added because
  their weights are not cached and they were not evaluated here.

## Embedding compatibility

Embeddings from different models or pipelines are never compared directly.
Every index row stores the pipeline version and model metadata, and search
excludes vectors from incompatible pipelines until the image is reprocessed.
`normalise_model_id` accepts common spellings/aliases; unknown model names
raise an error instead of silently falling back.

## Multi-prototype identity matching

`face_core/identity_matching.py` represents each named person by up to five
diverse reference faces (prototypes) selected with quality-weighted
farthest-point sampling. Matching blends the best individual similarity
(weight 0.40), the top-k prototype mean (0.35) and the centroid similarity
(0.25). A single unusual reference therefore cannot absorb unrelated faces,
while a new pose can still match one reference view. Scores remain ranking
signals, not calibrated probabilities.

## Embedding dimensions

Supported encoders use 128-D (SFace) or 512-D vectors (Buffalo_L, ArcFace,
Facenet512). Higher-dimensional pretrained models (256/768/1024-D) are not
registered because they are not installed and evaluated here; dimensions are
never padded, duplicated or projected to claim accuracy gains. A secondary
model, if added later, must use a separate vector space and model-specific
thresholds rather than mixing incompatible vectors into the primary index.

## Licensing

The registry records the upstream source and a license note for every model.
The project code is MIT; model weights from InsightFace, ArcFace and FaceNet
keep their own upstream terms. Check those terms before redistribution or
commercial use.
