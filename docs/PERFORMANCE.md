# Performance and scalability

## Measured runtime baseline (local, CPU)

Results below are single local runs and depend on hardware and storage.
They do not measure identity accuracy.

### Grouping (`scripts/benchmark_grouping.py`)

Synthetic improved hybrid grouping scaling (8 faces per identity, threshold
0.55, 512 dimensions). Latest report run (timings vary with host load; an
earlier isolated run measured 0.30 s / 1.07 s / 3.05 s):

| Faces | Identities | Time | Groups | Peak traced Python memory |
| ---: | ---: | ---: | ---: | ---: |
| 4,800 | 600 | 0.40 s | 833 | 62.1 MiB |
| 12,000 | 1,500 | 2.71 s | 1,929 | 170.5 MiB |
| 24,000 | 3,000 | 6.52 s | 3,904 | 280.8 MiB |

Peak memory is measured with `tracemalloc` on a second grouping pass and
covers Python allocations for the grouping pass and its input/result
structures; it excludes model inference and ChromaDB. These are single local
CPU runs on synthetic embeddings.

### Vector search (`scripts/benchmark_vector_search.py`)

Isolated ChromaDB search with synthetic 512-dimensional vectors. The generated
[benchmark report](benchmarks/README.md) runs 40 queries per size, requests up
to 50 neighbors and compares approximate hits with an exact cosine scan:

| Indexed vectors | Build | Search p50 | Search p95 | ANN recall@10 | ANN recall@50 | Exact top-1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.79 s | 22.05 ms | 73.43 ms | 1.0000 | 0.9950 | 1.0000 |
| 10,000 | 9.88 s | 50.64 ms | 117.21 ms | 0.9025 | 0.8275 | 1.0000 |

Timings vary between local runs (earlier runs measured 0.71 s build and
14.4 / 41.6 ms p50 at 1,000 / 10,000 vectors, and 85.9 / 104.6 ms p95). An
earlier isolated 100-query run measured 11.3 ms / 18.2 ms p50 / p95 at 1,000
vectors, 34.6 ms / 57.7 ms at 10,000 and 235.5 ms / 892.1 ms at 100,000
(build 91.6 s); ANN recall was not measured in that run. Random vectors are a
scalability check, not face-retrieval accuracy. Top-1 stayed exact at 10,000
vectors, but recall@10/50 drops, so HNSW parameters and indexes beyond 10,000
vectors still need evaluation. The full runnable report is
`.venv/bin/python scripts/benchmark_report.py` (about 1-2 minutes locally).

### Service and store scaling (`scripts/benchmark_service_scaling.py`)

Synthetic benchmark on a temporary local ChromaDB store with **10,000 faces,
2,500 images, 200 named persons** (40 faces each) and a SQLite sidecar with
**3,000 metadata-only faces / 300 persons**. Median of 3 repeats per
operation on a local CPU-only Linux host; peak traced Python memory is the
allocation peak of one measured call. The benchmark seeds real stores and
calls the real `FaceService`, store and FastAPI test client (no model
inference, no private photos). Full numbers:
[benchmarks/service_scaling.json](benchmarks/service_scaling.json).

| Operation | Before | After | Speedup | Peak memory before -> after |
| --- | ---: | ---: | ---: | ---: |
| `service.list_faces(limit=50)` | 829.54 ms | **11.01 ms** | 75x | 43.12 -> 0.23 MiB |
| `service.list_faces(limit=50, sort_by=image_path)` | 803.40 ms | **734.21 ms** | 1.1x | 43.22 -> 14.00 MiB |
| `service.get_person` | 2,622.18 ms | **7.64 ms** | 343x | 39.63 -> 0.15 MiB |
| `service.faces_of_person` | 8,143.09 ms | **7.61 ms** | 1,070x | 39.63 -> 0.18 MiB |
| `service.search_by_name` | 1,159.68 ms | **818.01 ms** | 1.4x | 39.49 -> 13.90 MiB |
| `service.list_persons` | 1,280.09 ms | **3.16 ms** | 405x | 39.63 -> 0.24 MiB |
| `service.candidates_for_person(limit=10)` | 5,818.21 ms | **256.38 ms** | 22.7x | 39.63 -> 0.93 MiB |
| `sidecar.get_faces_by_person_id` | 12.07 ms | **0.25 ms** | 48x | 6.55 -> 0.02 MiB |
| `sidecar.search_faces_by_name` | 8.15 ms | **2.47 ms** | 3.3x | 6.55 -> 0.02 MiB |
| `http.GET /persons/{person_id}` | 1,076.84 ms | **10.86 ms** | 99x | 39.70 -> 0.24 MiB |
| `http.GET /persons/{person_id}/faces` | 2,858.00 ms | **16.79 ms** | 170x | 39.73 -> 0.27 MiB |
| `http.GET /persons` | 1,248.28 ms | **8.97 ms** | 139x | 39.70 -> 0.33 MiB |
| `http.GET /faces?limit=50` | 874.16 ms | **18.75 ms** | 47x | 43.19 -> 0.31 MiB |

What changed:

- **Targeted lookups instead of full scans.** Person faces, face pages per
  media file, and per-person sidecar rows use indexed Chroma `where` filters
  and SQLite JSON expression indexes (`idx_detected_faces_person`,
  `idx_detected_faces_image_person`) instead of reading every metadata row.
- **Cached person directory.** `list_persons` and person lookups read a
  cached directory built with chunked scans and invalidated on every metadata
  write (face IDs are excluded from the cache).
- **Bounded-memory face paging.** Unfiltered pages use direct Chroma
  `offset`/`limit` paging; filtered or sorted pages stream metadata in chunks
  through a bounded top-K heap (about 14 MiB traced peak instead of 43 MiB).
- **Prototype-based candidate search.** `candidates_for_person` sends at most
  five person prototype vectors to the index instead of one vector query per
  assigned face. The ranking is approximate: it reflects prototype
  similarity, not an exact maximum over every assigned face.

Limits and honesty notes:

- **Sorted face pages and person-name search remain O(N) metadata scans**
  (bounded memory, single-digit to double-digit MiB), because ChromaDB has no
  order-by or substring index. They improve about 1.1x and 1.4x here and will
  grow linearly with the collection. Long-term options are a sidecar
  denormalized index or cursor pagination over a sorted table.
- **Host load affects absolute numbers.** One rerun under heavy concurrent
  desktop load (load average > 5) measured `get_person` at 105 ms and
  `search_by_name` at 7.7 s; the table uses the clean rerun. The noisy rerun is
  kept in the JSON artifact for transparency.
- **Only 10,000 faces were measured here.** No 100k/1M service/HTTP benchmark
  was run; extrapolate with care.

Reproduce:

```bash
.venv/bin/python scripts/benchmark_service_scaling.py --json /tmp/service_scaling.json
# faster check with fewer rows:
.venv/bin/python scripts/benchmark_service_scaling.py --faces 2000 --images 500 --persons 40 --sidecar 600 --sidecar-persons 60
```

## Processing costs added by this change

- **Quality profile:** one grayscale conversion, one Laplacian and basic
  statistics per detected face crop. This is negligible compared with
  detection and embedding inference.
- **Prototype selection:** at most five references per named person,
  computed from embeddings already stored in the local index. It scales with
  the number of named faces and does not regenerate embeddings.
- **Environment and weights:** models run through DeepFace with the ONNX
  runtime. Model weights load once on first use; no images or embeddings are
  uploaded anywhere.

## Reproduce

```bash
.venv/bin/python scripts/benchmark_grouping.py
.venv/bin/python scripts/benchmark_vector_search.py
.venv/bin/python scripts/benchmark_report.py
.venv/bin/python scripts/benchmark_service_scaling.py
.venv/bin/python scripts/evaluate_face_search.py data/demo_images --model Buffalo_L
```

Large-collection runs (100k-1M vectors) are optional and should be measured
on the target machine before tuning production settings.
