# Face 0.2.0 infrastructure verification (2026-12-31)

## Scope and compatibility

Base: `a255674227416d2dd059e0fc86d14dc8c6cceec7` (1.9.2). This is an intentional
numbering reset, not a model or code rollback. API version 1.4.0, existing
embeddings, database schema, identity grouping and UI remain intact. No models
were retrained; no historical tags, releases or live data were modified.

The HTTP service now authenticates before body parsing, bounds byte counts
(including chunked uploads) and active requests, limits multipart batches,
redacts public health data and protects authenticated responses from caching.
Blocking image inference and state-token work move off the event loop; upload
inference remains serialized. The service is a single-library boundary, not
a multi-tenant identity provider. The CLI preserves explicit configuration,
and importing package metadata does not initialize the face store.

The Docker entrypoint uses a per-volume process lock and guarded ownership
repair, drops privileges and persists DeepFace model weights. A distinct
volume is mandatory for each simultaneous instance. Model manifests follow
DeepFace's effective cache directory; this is trust-on-first-use verification,
not upstream signature verification. CI checks the actual dependency audit
and package build; release configuration protects the existing higher
version's `latest` image and adds SBOM/provenance.

## Observed checks

- Isolated macOS Python 3.12.16 environment: **490 passed, 1 skipped**, 36.65 s.
- Wheel and source distribution built locally; both passed `twine check`.
  Wheel metadata version 0.2.0 verified; request guard included.
- Measured with synthetic vectors/metadata, 2,000 faces, 500 media items,
  100 persons, three repetitions: [raw benchmark JSON](../benchmarks/service_0.2.0_mac_synthetic.json).
  Median list 50 faces 1.15 ms, sorted 1.07 ms, one person lookup 1.26 ms,
  person's faces 1.35 ms, HTTP face-page 3.33 ms, person directory 3.47 ms,
  person faces 4.88 ms. These are service/store measurements, not recognition
  accuracy or a same-hardware before/after speedup.
- Docker CLI unavailable on this Mac. Image build/start requires CI;
  no GHCR or PyPI publication was performed. No real-photo accuracy, large
  library recall, model-download inference, GPU or long-duration measurements
  were performed. Do not extrapolate synthetic timings to real photos.

## Dependency audit: residual risk, reviewed on 2026-12-31

The installed isolated test environment was scanned with pip-audit. The raw
report returned 14 findings (9 unique) across three package versions, with
no fixed versions reported. These are **not resolved vulnerabilities**.
The exact temporary exceptions below expire on 2027-01-31; the checker
fails on new IDs/versions, newly available fixes, skipped dependencies,
malformed or empty reports, and exceptions after expiry.

| Package | Advisory identifiers | Affected feature |
| --- | --- | --- |
| ChromaDB 1.5.9 | PYSEC-2026-311 / CVE-2026-45829 / GHSA-f4j7-r4q5-qw2c | Chroma HTTP collection-create remote-code injection before authentication |
| ChromaDB 1.5.9 | PYSEC-2026-3814 / CVE-2026-45833 / GHSA-36p7-vc44-83pf | Chroma HTTP authenticated collection-update code injection |
| ChromaDB 1.5.9 | PYSEC-2026-3815 / CVE-2026-45831 / GHSA-xph7-9rjv-w5fr | Chroma HTTP RBAC cross-tenant actions |
| ChromaDB 1.5.9 | PYSEC-2026-3813 / CVE-2026-45830 / GHSA-2wm9-hf6c-p5cr | Chroma HTTP authorization permits cross-tenant actions |
| orjson 3.13.0 | PYSEC-2026-4404 / CVE-2026-111186 / GHSA-gxwc-9pfr-x84p | compact sequence serialization heap overflow |
| orjson 3.13.0 | PYSEC-2026-4405 / CVE-2026-111189 / GHSA-xx49-6mph-j9xm | released memoryview reads |
| orjson 3.13.0 | PYSEC-2026-4403 / CVE-2026-111182 / GHSA-8w9h-qcf8-jg86 | JSON key-hash collision across parses |
| orjson 3.13.0 | PYSEC-2026-4406 / CVE-2026-120506 / GHSA-x24x-6cph-g679 | nested array heap corruption |
| Pillow 13.0.0 | CVE-2026-137940 / GHSA-rr9w-vmjp-9cg9 | ImageMath signed INT32_MIN/-1 divide/modulo overflow |

Face uses Chroma's embedded PersistentClient, not the Chroma HTTP server or
remote HTTP client; it exposes no arbitrary model repository or remote-code
flag. The inspected installed Chroma source imports orjson in HTTP server
and HTTP-client modules. Face does not call orjson directly; the request
guard uses Starlette JSONResponse. Face does not call Pillow ImageMath
arithmetic. These findings reduce observed reachability, not the severity
of the defects: the packages remain installed, and other indirect paths
or changes could expose them. Do not start a Chroma HTTP server from this
environment or expose Face directly to untrusted networks. Re-audit on
dependency changes and promptly upgrade when fixes are available.
