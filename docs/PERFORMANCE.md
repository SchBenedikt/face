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
.venv/bin/python scripts/evaluate_face_search.py data/demo_images --model Buffalo_L
```

Large-collection runs (100k-1M vectors) are optional and should be measured
on the target machine before tuning production settings.
