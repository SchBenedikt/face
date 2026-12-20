# Performance and scalability

## Measured runtime baseline (local, CPU)

Results below are single local runs and depend on hardware and storage.
They do not measure identity accuracy.

### Grouping (`scripts/benchmark_grouping.py`)

Synthetic improved hybrid grouping scaling (8 faces per identity, threshold
0.55, 512 dimensions):

| Faces | Identities | Time | Groups | Peak traced Python memory |
| ---: | ---: | ---: | ---: | ---: |
| 4,800 | 600 | 0.30 s | 833 | 62.1 MiB |
| 12,000 | 1,500 | 1.07 s | 1,929 | 170.5 MiB |
| 24,000 | 3,000 | 3.05 s | 3,904 | 280.8 MiB |

Peak memory is measured with `tracemalloc` on a second grouping pass and
covers Python allocations for the grouping pass and its input/result
structures; it excludes model inference and ChromaDB. These are single local
CPU runs on synthetic embeddings.

### Vector search (`scripts/benchmark_vector_search.py`)

Isolated ChromaDB search with synthetic 512-dimensional vectors, 100 queries
per size, up to 50 neighbors:

| Indexed vectors | Build | Search p50 | Search p95 |
| ---: | ---: | ---: | ---: |
| 1,000 | 0.54 s | 11.3 ms | 18.2 ms |
| 10,000 | 7.69 s | 34.6 ms | 57.7 ms |
| 100,000 | 91.6 s | 235.5 ms | 892.1 ms |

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
.venv/bin/python scripts/evaluate_face_search.py data/demo_images --model Buffalo_L
```

Large-collection runs (100k-1M vectors) are optional and should be measured
on the target machine before tuning production settings.
