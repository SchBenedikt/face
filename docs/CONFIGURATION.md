# Configuration

The app works without any configuration. Optionally everything can be
controlled via environment variables – easiest in the `.env` file in the
project folder (template: `.env.example`, copied once by setup). Real
environment variables take precedence over `.env`. **Never commit or share
the `.env`** – it is excluded via `.gitignore`.

## Environment variables

| Variable | Default | Effect |
| --- | --- | --- |
| `FACE_DATA_DIR` | `./data` | Location of the index (ChromaDB), images, backups and `settings.json`. Relative paths resolve from the project folder. In Docker fixed to `/app/data` (volume). |
| `FACE_PYTHON` | – | (Setup scripts only) path/command of a specific Python 3.11/3.12, e.g. `FACE_PYTHON=/usr/bin/python3.12 ./scripts/setup.sh`. |
| `FACE_FORCE_CPU` | off | `1` forces CPU mode (`CUDA_VISIBLE_DEVICES=-1`). Without it, a compatible GPU backend uses the graphics card. CPU thread limits are separate: `OMP_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMEXPR_NUM_THREADS`, `OPENBLAS_NUM_THREADS` (default `1` each, see `face_core/setup_env.py`). |
| `FACE_GROUPING_THRESHOLD` | `0.45` | Starting threshold for **suggestions** for identity grouping (Buffalo_L). Suggestions are always reviewed by you and never adopted automatically. |
| `FACE_GROUPING_MARGIN` | `0.04` | Additional safety margin for grouping suggestions. |
| `FACE_AUTO_ASSIGN_THRESHOLD` | `0.68` | Conservative threshold of the legacy API; the UI always requires review. |
| `FACE_AUTH_REQUIRED` | off | `1` enables the login requirement for shared deployments (see below). |
| `FACE_ALLOWED_EMAILS` | empty | Comma-separated exact email allowlist for login mode (wildcards are ignored; empty = everyone denied). |
| `FACE_SERVICE_TOKEN` | empty | Required on non-loopback binds unless explicitly opted out; protected endpoints require bearer auth; public health is redacted when configured. |
| `FACE_SERVICE_ALLOW_UNAUTHENTICATED` | off | Set to `1` only for isolated trusted networks such as an Immich worker. |
| `FACE_SERVICE_MAX_BATCH_BYTES` | `104857600` | Aggregate multipart image payload ceiling, with bounded framing. |
| `FACE_SERVICE_MAX_JSON_BYTES` | `16777216` | JSON request body limit, including chunked requests. |
| `DEEPFACE_HOME` | user home | DeepFace uses `<DEEPFACE_HOME>/.deepface/weights`; container stores this under the persistent data directory's model-cache. |
| `FACE_LIVE_CAMERA_HOST` | `127.0.0.1` | Bind address for the local live-camera WebSocket. Docker sets this to `0.0.0.0` inside the container and publishes the port on host loopback only. |
| `FACE_LIVE_CAMERA_PORT` | `0` (automatic) | Live-camera WebSocket port. Docker uses `8765`; forward that port to `127.0.0.1:8765` when starting the container manually. For HTTPS domains, route `/live/` to this internal port; see [Installation](INSTALLATION.md#https-domain--reverse-proxy). |
| `FACE_SCRFD_MODEL_PATH` | empty | Optional local SCRFD ONNX model file; weights are not bundled. Without it SCRFD is unavailable and skipped (no silent MTCNN/OpenCV substitution). |
| `FACE_SCRFD_INPUT_SIZE` | `640` | Square input size of the configured SCRFD ONNX export. |
| `FACE_METADATA_INDEX` | `on` | Set to `0`, `off`, `false` or `no` to disable the derived SQLite metadata index (`face_metadata.db`) and use the bounded scan fallback. |
| `FACE_TOMBSTONE_RETENTION_DAYS` | `30` | Days deletion tombstones are kept for `/v1/faces/deleted`; `0` keeps them forever. |
| `FACE_THUMBNAIL_CACHE_MB` | `128` | Disk limit for the persistent thumbnail cache in `data/thumbnails`; `0` stops caching new thumbnails. |

Further settings (model, thresholds, detector order, tiled detection) live in
`face_core/config.py` and can be changed in the app under **Settings**.
Detection settings (`detection_min_confidence`, `detection_min_face_size`,
`detection_input_size`, `detection_tile_size`, `detection_tile_overlap`,
`detection_min_tiled_image`, `detection_scales`, `detection_upscale`,
`detection_max_passes`, `detection_time_budget_ms`,
`detection_secondary_mode`, `detection_enhance`,
`detection_fallback_detectors`) are persisted in
`settings.json` and used by the **Custom** recognition profile, while named
profiles use precision-first built-in detector defaults (confidence 0.65 and at
least 20–30 px face size). Auto detection prefers SCRFD and falls back to
RetinaFace; MTCNN/OpenCV and the dlib/Haar fallbacks are opt-in to avoid
false faces on non-face images. See [DETECTION.md](DETECTION.md). The
active search threshold defaults to `0.40` (Buffalo_L) and the default
recognition profile is **Maximum Accuracy** (grouping threshold +0.02 and
ambiguity margin 0.05). The grouping engine itself defaults to:
`core_min_size=3`, `k_neighbors=20`,
`weak_threshold = threshold - 0.09`, `attach_tolerance=0.015` (bounded
singleton core attachment, stage D), max-affinity ambiguity guard on,
`pair_recovery_margin=None` (off), `cohesion_guard=True` (split large
low-cohesion clusters at 0.72 and dissolve weak two-face pairs below 0.50,
stage G), and `neighbor_backend="auto"` (exact blocked cosine below 50,000
valid faces, deterministic IVF-Flat at/above 50,000; tune `ivf_nlist` /
`ivf_nprobe` only for experiments). These are API parameters, not `FACE_*`
environment variables; see [SERVICE.md](SERVICE.md), [CLUSTERING.md](CLUSTERING.md)
and [benchmarks/README.md](benchmarks/README.md). No re-index is needed for
1.9.2 or the 0.2.0 numbering reset because embeddings, model and pipeline version are unchanged. Review
grouping keeps working with an index from an older pipeline version by
comparing only that stored version's vectors until a reindex is done.

`incremental_assignment` defaults to `off`; setting
it to `auto` enables opt-in automatic assignment of new faces to existing
named identities after processing (adaptive thresholds and ambiguity margins,
unvalidated defaults, ambiguous faces remain unassigned). Decisions carry
ranking-oriented confidence tiers (not calibrated probabilities), history
records the tier, and prototype updates use trust weights (manual/legacy 1.0,
high auto 0.5, provisional 0.15) so unreviewed automatic faces cannot
outweigh manual anchors. `POST /faces/assign` dry-runs the same operation.
`cluster_optimization` defaults to `off`; `review` starts a background
optimization pass that records proposals, and `auto` additionally applies
validated high-confidence duplicate merges for groups without manually
confirmed faces. All automatic actions are checkpointed and reversible.
`cluster_optimization_interval_hours` sets the periodic interval in hours
(default 24, range 1-168); it only applies when the mode is `review` or `auto`.
Changing the model (Buffalo_L vs ArcFace), detector
backend or tiled detection requires re-indexing all folders – the app guides
you with a backup and warnings (see section 6 in [USER-GUIDE.md](USER-GUIDE.md)).
`FACE_MODEL_WEIGHTS_DIR` overrides the folder checked by the local weight
checksum tool (default `~/.deepface/weights`).

## Changing address and port

```bash
./scripts/start.sh --port 8502                       # Linux/macOS
scripts\start.bat --port 8502                        # Windows
python scripts/bootstrap.py start --port 8502
```

Default is `127.0.0.1:8501` – local only. Do **not** bind to `0.0.0.0` or a
LAN/internet address without login protection: faces and embeddings are
biometric data (details: [SECURITY.md](../SECURITY.md)).

## Shared access with login (OIDC) – servers only

Only needed if the app is to be offered to **other people over the
network**. Local mode stays login-free and reachable only locally.

1. In the ignored file `.streamlit/secrets.toml` (never commit):
   ```toml
   [auth]
   redirect_uri = "https://face.example.com/oauth2callback"
   cookie_secret = "replace-with-a-long-random-secret"
   client_id = "your-oidc-client-id"
   client_secret = "your-oidc-client-secret"
   server_metadata_url = "https://identity.example.com/.well-known/openid-configuration"
   ```
2. Server environment: `FACE_AUTH_REQUIRED=1` and
   `FACE_ALLOWED_EMAILS=alice@example.com,bob@example.com`.
3. Behavior: without a (verified, exactly allowlisted) email, access is
   denied (“fail-closed”); an empty allowlist locks everyone out. The email
   is recorded in audit events for identity assignments.
4. Additionally put TLS/a reverse proxy in front of the app and only give
   access to trusted users.

## Hardware notes

- The app preserves the machine's CUDA visibility so a compatible
  GPU-capable DeepFace backend can use the GPU. The default install uses
  ONNX Runtime; TensorFlow/PyTorch backends need their DeepFace extras and
  matching GPU libraries.
- Set `FACE_FORCE_CPU=1` before starting to debug reproducibly CPU-only.
- Models download weights on first use (once); afterwards locally. The
  index converter excludes incompatible old vectors – after a pipeline
  change, reprocess folders via **Batch processing**.
