# Database architecture

Face keeps two authoritative local stores and one derived query index:

| Store | File | Role |
| --- | --- | --- |
| Vector store | `face_vectors.db` (ChromaDB) | Source of truth for embeddings, face metadata, person assignments and pipeline versions. |
| Detected-face sidecar | `detected_faces.db` (SQLite) | Source of truth for metadata-only detections that have no valid embedding. |
| Metadata index | `face_metadata.db` (SQLite) | Derived, denormalized copy of face metadata for indexed filtering, sorting, pagination, name search and change feeds. Rebuildable at any time. |
| Thumbnail cache | `thumbnails/` (JPEG files) | Derived, size-bounded disk cache of face and image thumbnails. Safe to delete. |

No embeddings or pixels are stored in the metadata index or the thumbnail
cache statistics. The index is a convenience layer: when it is disabled or
fails, the store falls back to its bounded ChromaDB and sidecar scans.

## Why a derived SQLite index

ChromaDB is good at vector similarity and exact metadata filters, but it has
no order-by, no substring search and no cheap offset or keyset paging over
sorted metadata. The previous implementation streamed every face metadata row
through Python and sorted or filtered it in memory for sorted face pages and
person-name searches. That work grows linearly with the number of faces.

SQLite fits the deployment model: it is already a dependency, stores one local
file, needs no server and supports transactions, WAL, expression-like
normalized columns and optional FTS5. Making SQLite the authoritative metadata
store would require dual writes into ChromaDB metadata and a larger migration;
a rebuildable derived index gets the query speed without changing the
authoritative data or the face ID scheme.

## Tables and columns

`faces` has one row per face id, with a `source` column (`vector` or
`sidecar`) and the complete original metadata JSON in `metadata_json`. Scalar
columns used by filters and sorts are extracted on write:

`face_id`, `image_path`, `person_id`, `first_name`, `middle_names`,
`last_name`, `full_name`, `person_name`, folded name columns
(`full_name_folded`, `first_name_folded`, `last_name_folded`), `birth_date`,
`birth_place`, `notes`, `added_at`, `updated_at`, `changed_at`, `location`,
`quality_score`, `detection_confidence`, `recognition_state`,
`embedding_status`, `hidden`, `source`.

`person_names` stores one row per named `person_id` with the folded full,
first and last name. Name search runs FTS5 over this deduplicated table instead
of indexing every face of the same person, so adding 500 faces of one person
writes one search row, not 500.

`deleted_faces` stores deletion tombstones: `face_id` (primary key),
`deleted_at` and the last known `person_id`. Re-adding a face id removes its
tombstone. Tombstones older than `FACE_TOMBSTONE_RETENTION_DAYS` (default 30,
`0` keeps them forever) are pruned during deletes.

`meta` stores `schema_version`, `last_rebuild_at` and future internal values.

### Indexes

Only query patterns used by the store are indexed:

| Index | Columns | Supported query |
| --- | --- | --- |
| `idx_faces_image_person` | `(image_path, person_id)` | Media file lookups and per-file people counts |
| `idx_faces_person_hidden` | `(person_id, hidden)` | Faces of one person, hidden filtering, counts |
| `idx_faces_person_added` | `(person_id, hidden, added_at, face_id)` | Sorted median-first page for one person without a temporary sort |
| `idx_faces_hidden_face_id` | `(hidden, face_id)` | Face-ID sorted pages |
| `idx_faces_added` | `(hidden, added_at, face_id)` | Default sorted face pages and date ordering |
| `idx_faces_image` | `(hidden, image_path, face_id)` | Sorted media pages |
| `idx_faces_name` | `(hidden, person_name, face_id)` | Sorted person-name pages |
| `idx_faces_unnamed` | `(hidden, added_at, face_id) WHERE person_id = ''` | Partial index for unassigned face pages |
| `idx_faces_changed` | `(changed_at, face_id)` | Incremental face sync keyset |
| `idx_deleted_changed` | `(deleted_at, face_id)` | Incremental deletion sync keyset |

`scripts/benchmark_metadata_index.py` records the SQLite `EXPLAIN QUERY PLAN`
lines and timings for these patterns in
[benchmarks/metadata_index.json](benchmarks/metadata_index.json). The measured
plans use `idx_faces_added` for sorted pages, `idx_faces_person_added` for
person-filtered pages, `idx_faces_unnamed` for unassigned pages,
`idx_faces_changed` for the change feed and the FTS virtual table plus
`idx_faces_person_hidden` for name search. Exact results vary with SQLite
version and data shape; check the artifact for the measured run.

## Unicode name search

Names are normalized before comparison: NFKD decomposition, combining marks
removed, case folding and whitespace collapsed. `Muller` matches an accented
spelling of the same name, `ANGSTROM` matches an accented spelling of
Angstrom, and Cyrillic or other scripts match by case.

For terms of at least three characters, the index uses an optional FTS5
`person_names_fts` virtual table with the `trigram` tokenizer over the folded
name columns of `person_names`. Trigram FTS supports arbitrary substring
matches; matching person IDs are then joined to `faces` and checked against
each face's own folded name columns, so renamed or partially updated people
never return mismatched faces. `person_names` and its FTS rows are updated in
the same transaction as face upserts, and only when the folded name text for a
person actually changes. When SQLite lacks FTS5 or the trigram tokenizer, or
for one- and two-character terms, the query falls back to `instr()` over the
normalized face columns. The legacy scan fallback in the store uses the same
folding function, so search results stay consistent when the index is disabled.
The FTS path was measured with synthetic data: deduplicating by person keeps
a 100,000-face index build near two seconds instead of minutes of per-face
trigram inserts.

## Consistency and recovery

- **Write-through sync.** Store writes (single add, batch add, stale-face
  cleanup, metadata updates, batch metadata updates, deletes, image deletes,
  collection clear) update the metadata index immediately after the
  authoritative write. Sidecar writes notify the index through a change
  callback registered when the store opens.
- **Idempotent upserts.** `INSERT ... ON CONFLICT(face_id) DO UPDATE` makes
  repeated writes and restarts safe.
- **Startup reconciliation.** `FaceMetadataIndex.ensure_synced` compares the
  per-source row counts with `collection.count()` and the sidecar count. It
  also runs `PRAGMA quick_check` and verifies the FTS row count against named
  rows. Any mismatch triggers a full rebuild from the authoritative stores.
- **Safe schema upgrade.** `schema_version` lives in `meta`. When a newer
  application sees an older derived schema, it drops and recreates the derived
  tables inside one transaction and rebuilds from source data. Existing
  ChromaDB and sidecar data are never modified. A crash between drop and
  rebuild leaves an empty derived database whose counts trigger the normal
  rebuild on next start.
- **Integrity diagnostics.** `GET /v1/index/integrity` (and
  `FaceService.metadata_integrity`) reports SQLite quick-check status, schema
  version, last rebuild time, file size and source/index counts. With
  `deep=true` it compares every face id and the indexed column values and
  metadata JSON against the source stores, and reports missing, orphaned and
  stale samples.
- **Safe rebuild.** `POST /v1/index/rebuild` (and
  `FaceVectorStore.rebuild_metadata_index`) recreates `faces`, `person_names` and `person_names_fts`
  from ChromaDB plus the sidecar in one transaction. The endpoint is
  authenticated like other write endpoints.

If the index file is corrupt, missing or cannot be created, the store logs a
warning and continues with the scan fallback; reads and writes still work.

## Privacy deletion

The Settings privacy action clears ChromaDB, the detected-face sidecar and
the derived metadata index, and removes the thumbnail cache directory.
`FaceMetadataIndex.clear_all` deletes all `faces`, `person_names`, `person_names_fts` and
`deleted_faces` rows, enables `PRAGMA secure_delete`, checkpoints the WAL and
runs `VACUUM` so cleared metadata does not remain in free pages. The sidecar
runs the same compaction on `clear()`. The metadata index file itself stays in
place (an open store may recreate a deleted file); its content is empty.

## Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `FACE_METADATA_INDEX` | `on` | Set to `0`, `off`, `false` or `no` to disable the derived index and use the scan fallback. |
| `FACE_TOMBSTONE_RETENTION_DAYS` | `30` | Retention window for deletion tombstones. `0` keeps tombstones indefinitely. |
| `FACE_THUMBNAIL_CACHE_MB` | `128` | Maximum total size of cached thumbnails in MiB. `0` disables writing new cached entries. |

## Upgrade behavior

Existing installations need no manual step. On first start with this version
the store creates `face_metadata.db` next to `face_vectors.db` and fills it
from ChromaDB and `detected_faces.db` in batches. Non-default collection
names use collection-scoped files (`face_metadata_<collection>.db` and
`detected_faces_<collection>.db`) so several collections in one directory do
not share rows. No embedding is recomputed
and no ChromaDB collection is changed. The first startup on a very large
library takes longer because the index is built once; later starts only
compare counts and quick-check the SQLite file. Older application versions
ignore the extra files, so rollback keeps working. See
[MIGRATION.md](MIGRATION.md).

## Known limits

- The index is a local single-process cache. It does not add multi-tenant
  row-level isolation or distributed write coordination.
- Only face, person, media and sync queries are served from the index.
  Person directory summaries and candidate similarity searches still use the
  store's targeted ChromaDB queries and caches.
- Name search is substring matching over folded names; it is not fuzzy
  spelling correction or phonetic matching.
- Measurements cover synthetic metadata up to 250,000 rows. One million rows
  and real multi-million photo libraries were not executed here; run the
  benchmark script on the target hardware to size disk and memory.
- Tombstones are keyed by face id only. Integrations that need to detect
  media deletion should use tombstones together with media batch lookups or a
  full reconciliation pass.
