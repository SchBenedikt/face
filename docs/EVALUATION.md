# Evaluation & measurements

This page summarizes the diagnostic measurements recorded in this
repository. All values are **diagnostics on public test datasets** – no
guarantee for another photo collection and no proof of identity.

- **Top-1**: the first result has the correct identity. **Top-5**: the
  correct identity appears among the first five.
- **Recall**: share of same-person pairs accepted at a threshold.
  **False-accept rate**: share of different-person pairs wrongly accepted.
  Neither value is the probability that an individual search result is the
  same person.
- **AUC** summarizes discrimination across all thresholds; **EER** is the
  point where false-accept and false-reject rates are equal.

## Face-search quality on diagnostic datasets

| Dataset and task | Model / operating point | Measured result |
| --- | --- | --- |
| LFW retrieval sample: 299 embedded images, 62 identities, seed 2026 | Buffalo_L | Top-1 99.7% (1 error); Top-5 99.7% |
| Same LFW retrieval sample | FaceNet512 | Top-1 98.3% (5 errors); Top-5 99.3% |
| LFW pair comparison: 576 same-person + 43,975 different-person pairs | Buffalo_L, threshold 0.40 | Same-person recall 87.2%; 0 different-person accepted |
| Same LFW pair set | Buffalo_L, threshold 0.30 | Recall 95.5%; 10/43,975 different-person accepted (0.023%) |
| Same LFW pair set | FaceNet512, threshold 0.60 | Recall 82.8%; 58/43,975 different-person accepted (0.132%) |
| LFW sample: 299 images, 62 identities, seed 2026 | ArcFace | Top-1 98.0%; Top-5 99.3%. At 0.40: recall 83.2%, false-accept rate 0.273% |
| CFP frontal/profile: 995 valid pairs from 10 folds | ArcFace | AUC 0.861; EER 22.8%. At 0.40: 110/499 same accepted, 1/496 different |
| Same CFP pairs | Buffalo_L | AUC 0.796; EER 28.7%. At 0.40: 1/499 same, 0/496 different accepted |

The CFP sample requested 1,000 pairs (50 same-person and 50 different-person
pairs per fold); embedding succeeded for 1,696 of 1,699 usable images. The
LFW sample favors Buffalo_L for this retrieval task. CFP shows the harder
pose-change case: at the tested 0.40 threshold, both models miss many
genuine pairs. Threshold 0.40 is therefore a starting point supported by
these particular LFW diagnostics, not a universal or individually
calibrated confidence level. Image pairs share source images, so their
errors are correlated; the LFW sample is not the official cross-validated
protocol. These datasets do not establish performance for every age,
demographic, camera, pose, or user collection.

An earlier LFW center-crop sample (299 images, seed 42) gave both models
99.3% Top-1 retrieval. A separate 200-pair full-frame sample gave Buffalo_L
187/200 same-person accepts and 0/200 different-person accepts at 0.30;
FaceNet512 gave 185/200 and 0/200 at 0.50. The crop and pair construction
differ from the table above, so these are supporting diagnostics only.

To repeat the matched retrieval comparison, install optional `scikit-learn`
and run `.venv/bin/python scripts/evaluate_face_search.py --lfw-people --max-images
300 --seed 2026`. Pair evaluation: `.venv/bin/python scripts/evaluate_lfw_pairs.py
--pairs-per-class 200`; specify `--thresholds` to inspect other operating
points. LFW downloads are cached outside the repository.

## Vector-search runtime (benchmark)

Isolated ChromaDB retrieval with synthetic 512-dimensional vectors, per
size 100 queries requesting up to 50 neighbors. It does not include image
loading, face detection, or embedding generation, and random vectors do not
measure identity accuracy.

| Indexed vectors | Query latency p50 | Query latency p95 |
| ---: | ---: | ---: |
| 1,000 | 8.6 ms | 13.1 ms |
| 10,000 | 25.3 ms | 33.7 ms |
| 100,000 | 166.4 ms | 189.3 ms |

These are one-run local measurements and depend on hardware and storage.
Repeat them on the target machine with
`.venv/bin/python scripts/benchmark_vector_search.py`. Search covers only images
indexed in this application's database; it does not search the public web.

## Further diagnostics

- Larger CFP diagnostic: 50 same + 50 different pairs from each of the 10
  official folds (1,000 requested pairs); the pipeline scored 995 pairs
  using 1,696 of 1,699 usable images (AUC/EER/0.40 values in the table
  above).
- Controlled ArcFace preprocessing pilot (10 same + 10 different pairs per
  CFP fold, seed 20261123, 199 valid pairs): DeepFace-specific ArcFace
  normalization scored AUC 0.867 / EER 21.6%, while the current `base`
  normalization scored AUC 0.869 / EER 21.1%. At 0.40 they accepted 21/99
  and 26/99 genuine pairs respectively, with 0/100 different-person pairs
  accepted by either. No reason to change ArcFace preprocessing.
- Grouping thresholds are model-dependent: with ArcFace the existing 0.35
  threshold merged 62 identities into 35 groups (6.8% pairwise precision).
  At 0.55: 100% precision, 64.8% recall, but 127 groups. Do not reuse the
  Buffalo_L grouping threshold for ArcFace.
- Repeat/expand the CFP comparison:
  `.venv/bin/python scripts/evaluate_cfp_pairs.py /path/to/cfp --pairs-per-class 50 --seed 20261123 --models Buffalo_L ArcFace --thresholds 0.30,0.35,0.40,0.45,0.50 --embedding-cache /path/to/cache.npz --output /path/to/results.json`.
  `--pairs-per-class 0` uses all 7,000 official pairs. The optional cache
  contains derived face embeddings – keep it local and delete it afterwards.
- These diagnostics do not establish web-scale retrieval performance or a
  comparison with commercial services. Quality depends on source images,
  face size, pose, lighting, and the indexed collection. Review results
  manually; never use them as identity proof or for high-stakes decisions.

## Evaluating your own collection

Put images in one subdirectory per identity and run:

```bash
python scripts/evaluate_face_search.py data/demo_images
```

The report includes face-detection coverage, Top-1/Top-5 retrieval, and
same-identity recall versus different-identity false-accept rate at
selected thresholds. The included 32-image sample returned 100% Top-1 and
Top-5 retrieval. Images with zero or multiple detected faces are excluded
from identity scoring.
