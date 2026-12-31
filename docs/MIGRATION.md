# Migration and compatibility

This change does not require rebuilding existing indexes.

## What stays compatible

- `EMBEDDING_PIPELINE_VERSION` and the active preprocessing path are
  unchanged for Buffalo_L and ArcFace. Existing vectors remain searchable.
- Named people, manual assignments, per-face assignment history and learned
  identity feedback stay intact.
- The ChromaDB collection schema and face ID scheme are unchanged.

## New optional metadata

Newly processed faces store these optional fields in face metadata:

| Field | Meaning |
| --- | --- |
| `quality_score` | Reliability heuristic in 0..1, not identity confidence |
| `detection_confidence` | Primary detector confidence when available |
| `quality_flags` | Comma-separated flags such as `blurry` or `small` |

Old rows without these fields keep working. Prototype selection treats a
missing quality score as weight 1.0. Existing rows are not rewritten
automatically; they get quality metadata the next time their image is
reprocessed, or earlier through the resumable backfill in **Settings** or
`python scripts/refine_quality.py [--limit N]`. The backfill reads source
images and stored face boxes without re-embedding and skips scored rows.

## Learned feedback file

Identity feedback lives in `identity_feedback.json` next to the vector index
inside the data directory. It contains face ID pairs and decisions only, no
images or embeddings. Deleting the file or using **Reset learned feedback**
in **Review groups** removes the rules. The privacy deletion in Settings
removes the file together with the index.

## Scaling and API v1 update

- **No schema or embedding migration is required.** ChromaDB collection names,
  embedding pipeline versions and face IDs are unchanged. Existing vectors,
  names and manual corrections remain valid.
- **Sidecar indexes are created in place.** On first open, the SQLite sidecar
  (`detected_faces.db`) creates two JSON expression indexes
  (`idx_detected_faces_person`, `idx_detected_faces_image_person`) with
  `CREATE INDEX IF NOT EXISTS`. This is idempotent and safe on existing
  databases; if the bundled SQLite lacks JSON1 support the code falls back to
  the previous lookup path without failing. No rows are rewritten.
- **Hidden people use a `hidden` metadata flag.** Existing people default to
  `hidden: false`. Hiding a person sets `hidden: true` on its faces (a metadata
  update, no re-embedding). Older application versions ignore the flag and
  show hidden people again; restore them before downgrading if needed.
- **HTTP API:** all REST endpoints remain at their root paths and are also
  served under `/v1`. Existing clients need no change. `GET` JSON responses
  now include an `ETag` header and answer `If-None-Match` with `304`; clients
  that do not send the header behave as before. `/health` adds
  `api_version` (the OpenAPI schema version is `1.3.0`).
- **No new mandatory dependency** was added for the optimizations (they use
  ChromaDB `where` filters, chunked reads, `heapq` and SQLite JSON1).

## Phase II: derived metadata index, tombstones and thumbnails

- **Automatic derived index creation.** On first start the store checks for
  `face_metadata.db` next to `face_vectors.db`. If it is missing or its
  schema version differs, the store creates it and fills it from ChromaDB and
  `detected_faces.db` in batches. Other collection names use scoped files
  (`face_metadata_<collection>.db`, `detected_faces_<collection>.db`). No
  vector, face ID, name, hidden state, manual correction or pipeline version
  changes. No image is re-read and no
  embedding is recomputed. On large libraries the first start takes longer
  because of this one-time build.
- **Safe upgrades and crashes.** Derived tables live in one SQLite file with a
  `schema_version` row. A schema change drops and recreates only the derived
  tables inside a transaction; startup reconciliation compares row counts and
  runs `PRAGMA quick_check` and rebuilds when anything differs. An interrupted
  build is repeated on the next start.
- **Fallback and opt-out.** Set `FACE_METADATA_INDEX=off` to keep using the
  previous scan paths. If the file cannot be created or an index query fails,
  the store logs a warning and falls back to the bounded scans; reads and
  writes continue.
- **Deletion tombstones.** Deleting a face writes its ID to `deleted_faces`
  in the derived index (never to ChromaDB metadata). A sidecar row deletion
  never tombstones a face ID that ChromaDB still owns. Tombstones expire
  after 30 days by default (`FACE_TOMBSTONE_RETENTION_DAYS`) and are removed
  when a face ID is added again. `GET /v1/faces/deleted` exposes them for
  incremental sync; when the index is disabled that endpoint returns `409`
  and capability discovery omits `metadata_index` and `deletion_tombstones`.
- **HTTP API 1.4.0.** Additive update: `GET /v1/faces` and `GET /v1/persons`
  accept `after` and return `page.next_cursor`; new `GET /v1/faces/deleted`,
  `GET /v1/index/integrity` and `POST /v1/index/rebuild`; JSON `ETag`
  validation for store listings uses a store state token and answers matching
  conditional requests before the handler runs; dynamic endpoints (processing
  status, health, diagnostics) use a body hash so a `304` is only returned for
  the same content. Wildcard validators never turn missing or binary routes
  into `304`. Thumbnail endpoints add ETags and `304` responses with
  `Cache-Control: private`. Existing clients and root paths keep working
  (`/health` reports `api_version` `1.4.0`).
- **Thumbnail cache.** Generated thumbnails are stored under
  `data/thumbnails` and bounded by `FACE_THUMBNAIL_CACHE_MB`. The folder is
  derived data and can be deleted at any time. The privacy deletion removes
  it, clears the sidecar and metadata index, and compacts both SQLite files
  so deleted metadata is not left in free pages.
- **Older versions.** A previous release ignores `face_metadata.db` and
  `data/thumbnails` and keeps reading ChromaDB and `detected_faces.db`, so
  rollback works without conversion. Deletions made with the new version
  still remove ChromaDB rows as before.

## Rollback

No database migration is destructive. To roll back the application code,
keep the existing data directory and use the previous version. Extra metadata
fields are ignored by older versions. If embeddings were regenerated after
switching models, restore them from the embedding-inclusive backup created
by Settings or reprocess the source images with the previous model.
