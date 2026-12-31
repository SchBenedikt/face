# Face HTTP API v1

Reference for the versioned REST API of `face-search-service`. OpenAPI
documentation is generated at `/openapi.json` and served interactively at
`/docs` (redoc at `/redoc`). The OpenAPI schema version is reported in
`info.version`; `GET /health` and `GET /v1/health` report `api_version`, and
`GET /v1/capabilities` lists `api_versions` and the package `version`.

The Python library behind the API is described in [SERVICE.md](SERVICE.md).

## Versioning and compatibility

- All REST endpoints are available under the versioned prefix `/v1`
  (`/v1/persons`, `/v1/faces`, ...). This is the canonical interface for new
  integrations.
- The same handlers remain available at the legacy root paths
  (`/persons`, `/faces`, ...) for existing clients. Both prefixes return the
  same data and share the same ETag.
- Additive changes (new endpoints, new optional query parameters, new response
  fields) can arrive in any minor API version. Existing field names and
  meanings stay stable within v1; breaking changes require a new prefix.
- `GET /health` and `GET /v1/health` report `api_version`. `GET /capabilities`
  lists the API versions and feature flags the service supports.
- The Immich-compatible endpoints (`GET /`, `GET /ping`, `POST /predict`) keep
  their own contract and stay at the root.

## Authentication and authorization

- The service has no user accounts. Bind it to loopback or a private network,
  and put TLS and an identity proxy in front for remote use.
- When `FACE_SERVICE_TOKEN` is set, every endpoint except `/health`, `/v1/health`,
  `/ping` and the OpenAPI pages requires `Authorization: Bearer <token>`.
  Immich does not send this header, so leave the token unset when Immich
  connects directly.
- The service does not know Nextcloud file permissions. Callers must only
  quote paths, person IDs and faces of files the current user may access.
- Raw embeddings are never returned by REST endpoints other than `/predict`
  (the Immich contract) and the explicit opt-in `POST /detect` with
  `include_embeddings=true`.

## Errors, pagination, conditional requests

Errors use `detail` as a string or as `{"code", "message"}`:

```json
{"detail": {"code": "not_found", "message": "unknown person_id: person-x"}}
```

| Status | Meaning |
| --- | --- |
| 400 | Business rule rejected the request (for example a missing file) |
| 401 | Missing or invalid bearer token |
| 404 | Unknown person, face or media file |
| 409 | Conflict (for example a merge that can no longer be undone) |
| 413 | Upload larger than `max_image_bytes` |
| 422 | Invalid input: unknown fields, wrong types, bad parameters |
| 503 | Index or service unavailable |

Most list endpoints use `limit` and `offset` and return a `page` object with
`total`, `offset`, `limit` and `has_more`. `GET /v1/faces` and
`GET /v1/persons` also return `next_cursor`; pass it as `after` to continue
with keyset pagination that stays fast and stable on deep pages. The
`/faces/changes` and `/faces/deleted` feeds use their own `cursor`/`after`
tokens (see below). Limits are bounded (1 to 1000 for faces and persons;
media batches accept up to 500 paths).

Successful JSON responses on `GET` requests carry a weak ETag
(`W/"<sha1>"`) and `Cache-Control: no-cache`. The validator combines the
request target with a store state token, so a matching `If-None-Match` is
answered with `304 Not Modified` before the endpoint handler runs and no
store query is executed. Writes bump the state token and change the ETag
automatically. The `/v1` prefix is ignored in the validator: legacy and
versioned URLs share one ETag.

Thumbnail responses (`/faces/{id}/thumbnail`, `/persons/{id}/thumbnail`)
carry a content-based ETag, answer `If-None-Match` with `304`, and send
`Cache-Control: private, max-age=300` so shared caches do not store private
face crops. Generated JPEGs are cached on disk under
`data/thumbnails` (bounded by `FACE_THUMBNAIL_CACHE_MB`, default 128 MiB)
keyed by source path, file size, modification time, crop box and size.

```bash
curl -i http://127.0.0.1:8000/v1/persons
curl -H 'If-None-Match: W/"<hash>"' http://127.0.0.1:8000/v1/persons
```

## System and capabilities

| Method and path | Purpose |
| --- | --- |
| `GET /v1/health` | Readiness, model, pipeline version and `api_version` |
| `GET /v1/capabilities` | API versions, feature flags, models, recognition profiles |
| `GET /v1/stats` | Collection counters |
| `GET /v1/processing/status` | Health, face counts, pending sidecar faces, rescan job status, thumbnail cache statistics |
| `GET /v1/index/integrity` | Derived SQLite metadata index report (`deep=true` compares every face id) |
| `POST /v1/index/rebuild` | Rebuild the derived SQLite metadata index from vector + sidecar stores |
| `GET /v1/processing/errors` | Faces with processing errors (`limit`, `offset`) |
| `GET /v1/detection/capabilities` | Detection profiles, detectors and SCRFD status |
| `POST /v1/detection/configure` | Override the detection policy for this service process |
| `POST /v1/detect` | Detect faces in an uploaded image |
| `POST /v1/detection/refine` / `GET /v1/detection/refine/status` / `POST /v1/detection/refine/cancel` | Missed-face rescan job |
| `POST /v1/images/reprocess` | Selective image reprocessing job |

Example (`/capabilities`):

```json
{
  "models": {
    "buffalo_l": {"model_id": "buffalo_l", "display_name": "Buffalo_L",
                  "embedding_dimension": 512, "similarity_threshold": 0.4,
                  "ui_selectable": true}
  },
  "profiles": {"fast": {"profile": "fast", "min_confidence": 0.65}},
  "service": {
    "version": "1.9.2",
    "api_versions": ["v1"],
    "features": ["person_management", "face_management", "media_integration",
                 "incremental_sync", "thumbnails", "conditional_requests",
                 "cursor_pagination", "deletion_tombstones", "metadata_index",
                 "thumbnail_cache"]
  }
}
```

Example (`/processing/errors`):

```json
{
  "errors": [
    {
      "face_id": "side_a_0",
      "image_path": "/library/a.jpg",
      "processing_errors": "insufficient_quality",
      "detection_state": "detected",
      "embedding_status": "unavailable"
    }
  ],
  "count": 1
}
```

## People

| Method and path | Purpose |
| --- | --- |
| `GET /v1/persons` | List or search people: `q`, `limit`, `offset`, `sort` (`name`, `face_count`), `include_hidden`, `after` cursor |
| `GET /v1/persons/{person_id}` | One person record |
| `PATCH /v1/persons/{person_id}` | Rename or update profile fields |
| `GET /v1/persons/{person_id}/faces` | Person record and all assigned faces |
| `GET /v1/persons/{person_id}/media` | Media files showing the person (`limit`, `offset`) |
| `GET /v1/persons/{person_id}/stats` | Face count, image count, first/last seen, average quality, recognition states |
| `GET /v1/persons/{person_id}/thumbnail` | JPEG thumbnail of the best reference face (`size` 16 to 1024) |
| `GET /v1/persons/{person_id}/candidates` | Unassigned faces similar to the person (`limit`, `min_similarity`) |
| `POST /v1/persons/{person_id}/split` | Remove faces from a person: `{"face_ids": ["..."]}` |
| `POST /v1/persons/{person_id}/hide` | Hide the person from default listings (`actor` optional) |
| `POST /v1/persons/{person_id}/restore` | Restore a hidden person |
| `POST /v1/persons/merge` | Merge `source_person_id` into `target_person_id` |
| `POST /v1/persons/merge/undo` | Undo a merge using the returned `merged_at` |

`GET /v1/persons` response:

```json
{
  "persons": [
    {
      "person_id": "person-ada",
      "full_name": "Ada Lovelace",
      "first_name": "Ada",
      "middle_names": "",
      "last_name": "Lovelace",
      "birth_date": "",
      "birth_place": "",
      "notes": "",
      "face_count": 3,
      "hidden": false
    }
  ],
  "page": {"total": 1, "offset": 0, "limit": null, "has_more": false,
           "next_cursor": null}
}
```

For deep pagination request `limit=100` (or similar), then send the returned
`page.next_cursor` as `after` with the same filters and sort. `total` keeps
counting all matching people; `has_more` and `next_cursor` describe the page
from the cursor onward.

`PATCH /v1/persons/{person_id}` accepts any of `full_name`, `first_name`,
`middle_names`, `last_name`, `birth_date`, `birth_place`, `notes` and
`actor`. A single `full_name` is split into name parts. Every assigned face
(embedded and metadata-only) receives the new fields and an
`updated_person` entry in its assignment history. Updated fields are returned
by `GET /v1/persons/{person_id}` and `GET /v1/persons`. Unknown fields, empty
payloads and non-string values return 422.

```bash
curl -X PATCH http://127.0.0.1:8000/v1/persons/person-ada \
  -H 'Content-Type: application/json' \
  -d '{"full_name": "Ada Byron", "notes": "Mathematician", "actor": "editor"}'
```

Split removes the listed faces from the person (unknown face IDs are returned
in `skipped_face_ids`):

```json
{"success": true, "person_id": "person-ada",
 "removed_face_ids": ["face_a_1"], "skipped_face_ids": []}
```

Merge moves every face of the source person to the target person:

```json
{"success": true, "source_person_id": "person-charles",
 "target_person_id": "person-ada", "merged_faces": 1,
 "merged_at": "2026-12-31T10:00:00.123456",
 "target_name": "Ada Lovelace", "error": null}
```

Undo requires `source_person_id`, `target_person_id` and `merged_at`. It
restores the source person and moves the faces back; faces changed since the
merge are skipped. It returns `{"success": true, "undone_faces": 1,
"skipped_faces": 0, "error": null}`.

Hidden people stay readable by ID and through `include_hidden=true`, but are
left out of default person lists, face lists and media queries. Hidden faces
carry `hidden: true` metadata.

## Faces

| Method and path | Purpose |
| --- | --- |
| `GET /v1/faces` | Filtered page: `limit`, `offset`, `sort_by` (`added_at`, `image_path`, `person_name`, `face_id`), `descending`, `person_id`, `image_path`, `unnamed`, `include_hidden`, `after` cursor |
| `GET /v1/faces/changes` | Incremental sync: faces added or updated since `since` (ISO 8601), keyset `after` cursor, `limit` |
| `GET /v1/faces/deleted` | Incremental sync: deletion tombstones since `since`, keyset `after` cursor, `limit` |
| `GET /v1/faces/{face_id}` | One face record (no embedding) |
| `GET /v1/faces/{face_id}/thumbnail` | JPEG crop (`size` 16 to 1024) |
| `PUT /v1/faces/{face_id}/name` | Assign a name: `{"name": "Ada Lovelace", "actor": "..."}` |
| `DELETE /v1/faces/{face_id}/name` | Remove the name from a face (correct an assignment) |
| `POST /v1/faces/{face_id}/reprocess` | Request recognition of the face's media file (`apply` default `true`) |
| `DELETE /v1/faces/{face_id}` | Delete one face |
| `GET /v1/faces/groups` | Group unnamed faces into review clusters |
| `POST /v1/faces/assign` | Conservative incremental assignment (dry run by default) |
| `GET/POST/DELETE /v1/faces/feedback` | Learned same/different constraints |

`GET /v1/faces` returns `{"faces": [FaceRecord...], "page": {...}}`. A
`FaceRecord` contains `face_id`, `image_path`, `person_id`, `person_name`,
`box` (`top`, `right`, `bottom`, `left`), `added_at`, `quality_score`,
`detection_confidence`, `quality_flags`, `detection_state`,
`embedding_status`, `recognition_state`, `manual_confirmed` and `landmarks`,
never the embedding vector. Filtered, sorted and cursor pages are served by
the derived SQLite metadata index through targeted indexes, so they do not
scan all faces; when the index is disabled or unavailable the store falls
back to its bounded top-K heap scan. `page.next_cursor` is an opaque
base64url token holding the last sort key and face id; pass it as `after`
with the same filters and sort order to continue without offset drift. The
server does not bind the cursor to a query, so reusing a cursor with
different filters is caller error. Hidden faces are excluded unless
`include_hidden=true` is passed.

Example:

```bash
curl 'http://127.0.0.1:8000/v1/faces?person_id=person-ada&limit=25&sort_by=image_path'
curl 'http://127.0.0.1:8000/v1/faces?unnamed=true&include_hidden=false'
curl -X DELETE 'http://127.0.0.1:8000/v1/faces/face_a_1/name?actor=editor'
curl -o face.jpg 'http://127.0.0.1:8000/v1/faces/face_a_0/thumbnail?size=128'
```

## Media integration

| Method and path | Purpose |
| --- | --- |
| `GET /v1/media/faces?path=...` | Faces, people and counts for one file |
| `POST /v1/media/batch` | Status and people for up to 500 paths |
| `GET /v1/media?person_ids=a,b&match=any\|all` | Media showing one or more people |

`GET /v1/media/faces` response:

```json
{
  "image_path": "/library/a.jpg",
  "indexed": true,
  "face_count": 3,
  "embedded_faces": 2,
  "unembedded_faces": 1,
  "status": "indexed",
  "people": [{"person_id": "person-ada", "full_name": "Ada Lovelace", "face_count": 3}],
  "faces": [{"face_id": "face_a_0", "person_id": "person-ada",
             "person_name": "Ada Lovelace", "embedding_status": "embedded",
             "box": {"top": 10, "right": 110, "bottom": 110, "left": 10}}]
}
```

`status` for one file is `indexed` when faces exist and `not_indexed`
otherwise. `people` lists only named people (hidden-face metadata is not
filtered here because the caller asked for this specific file).

`POST /v1/media/batch` request and response:

```json
{"paths": ["/library/a.jpg", "/library/b.jpg", "/library/new.jpg"],
 "include_faces": false}
```

```json
{
  "results": [
    {"image_path": "/library/a.jpg", "indexed": true, "status": "indexed",
     "face_count": 3, "embedded_faces": 2, "unembedded_faces": 1,
     "people": [{"person_id": "person-ada", "full_name": "Ada Lovelace", "face_count": 3}]},
    {"image_path": "/library/new.jpg", "indexed": false, "status": "not_indexed",
     "face_count": 0, "embedded_faces": 0, "unembedded_faces": 0, "people": []}
  ],
  "count": 3
}
```

Batch status values are `indexed` (embedded faces exist), `unembedded_only`
(metadata-only detections exist) and `not_indexed`. Set `include_faces=true`
to add face records with bounding boxes.

`GET /v1/media?person_ids=person-ada,person-charles&match=any` returns media
items with `image_path`, `face_count`, `person_ids` and `person_names`;
`match=all` requires every listed person to appear in the file. Hidden
people are excluded unless their faces are explicitly listed elsewhere.

## Incremental synchronization

`GET /v1/faces/changes?since=<ISO 8601>&limit=500` returns faces whose
`added_at` or `updated_at` is newer than `since`, ordered by change time and
face id, with `changed_at` per face. Pass the opaque `cursor` from the
previous response as `after` to fetch the next page. Pages use a keyset over
`(changed_at, face_id)`, so faces that share one timestamp (for example from
a person rename or batch metadata update) are never skipped at page
boundaries. `total` counts matching faces from the current cursor onward.
Invalid `since` or `after` values return 422:

```json
{
  "faces": [{"face_id": "face_b_0", "changed_at": "2026-12-31T10:00:00", "...": "..."}],
  "total": 1,
  "limit": 500,
  "has_more": false,
  "since": "2026-01-01T12:00:00",
  "after": null,
  "cursor": "2026-12-31T10:00:00|face_b_0"
}
```

Next page: pass the same `since` and the cursor as `after` (URL-encode the
`|` as `%7C`):

```bash
curl 'http://127.0.0.1:8000/v1/faces/changes?since=2026-01-01T12:00:00&limit=500&after=2026-12-31T10:00:00%7Cface_b_0'
```

Deletions use a separate tombstone feed. `GET /v1/faces/deleted?since=<ISO 8601>&limit=500`
returns `{"deleted": [{"face_id": "...", "deleted_at": "..."}], "total": N,
"limit": 500, "has_more": false, "since": "...", "after": null,
"cursor": "<deleted_at>|<face_id>"}` ordered by deletion time and face id.
Pass the returned `cursor` as `after` with the same `since` to page through
tied timestamps. Tombstones expire after `FACE_TOMBSTONE_RETENTION_DAYS`
(default 30; `0` keeps them indefinitely) and are removed when a face id is
re-added. Deletions made before the retention window or before tombstones
existed should be reconciled with `POST /v1/media/batch` (paths that return
`not_indexed`) or a fresh `GET /v1/faces` page. The external application
should store the returned `face_id`, `person_id`, `image_path`, bounding box
and deletion tombstones as its own mapping and never read Face database files
directly.

## Nextcloud integration notes

- **Stable media identifiers:** pass Nextcloud file paths as `path` /
  `paths` / `image_path`; the API returns the same string so callers can map
  results back to their file IDs.
- **Rendering photo timelines:** use `POST /v1/media/batch` with batches of up
  to 500 paths and `include_faces=false` to avoid one request per thumbnail.
- **Face tagging overlays:** use `POST /v1/media/batch` with
  `include_faces=true` (or `GET /v1/media/faces`) to receive bounding boxes.
- **Person management:** `PATCH /v1/persons/{id}`, `POST /v1/persons/merge`,
  `POST /v1/persons/merge/undo`, `POST /v1/persons/{id}/split`,
  `POST /v1/persons/{id}/hide`, `POST /v1/persons/{id}/restore` cover user
  corrections. Manual changes are recorded in assignment history.
- **Recognition completion:** there are no webhooks yet; poll
  `GET /v1/processing/status`, `GET /v1/faces/changes` and
  `GET /v1/faces/deleted` with the keyset cursors (see
  [ROADMAP.md](ROADMAP.md), item 9.11).
- **Index diagnostics:** `GET /v1/index/integrity` and `POST /v1/index/rebuild`
  check or recreate the derived metadata index without touching embeddings,
  names or manual corrections. See [DATABASE.md](DATABASE.md).
- **Permissions:** the service does not enforce Nextcloud file ACLs. The
  integrating app must check permissions before quoting paths and before
  showing results, and must run the service on a trusted boundary.
