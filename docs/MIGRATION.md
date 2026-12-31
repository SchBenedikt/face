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

## Rollback

No database migration is destructive. To roll back the application code,
keep the existing data directory and use the previous version. Extra metadata
fields are ignored by older versions. If embeddings were regenerated after
switching models, restore them from the embedding-inclusive backup created
by Settings or reprocess the source images with the previous model.
