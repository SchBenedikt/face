# 🔍 Advanced Face Recognition Search System

<div align="center">

![Python](https://img.shields.io/badge/python-v3.12-blue.svg)
![Streamlit](https://img.shields.io/badge/streamlit-1.49+-red.svg)
![Issues](https://img.shields.io/github/issues/SchBenedikt/face.svg)

**Local face search with Buffalo_L embeddings, aligned face crops, and a ChromaDB index**

[📖 Documentation](#-documentation) • [⚡ Quick Start](#-quick-start) • [🎯 Features](#-key-features) • [🧠 Models and Search](#-models-and-search) • [🛠️ Installation](#-installation) • [🤝 Contributing](#-contributing)

[Feature status and limitations](FEATURES.md) • [Testing and CI](TESTING_GUIDE.md)

</div>

## 📚 Table of Contents

- [🚀 Quick Start](#-quick-start)
- [🌟 What Makes This Special?](#-what-makes-this-special)
- [🎯 Key Features](#-key-features)
- [🧠 Models and Search](#-models-and-search)
- [🏗️ Architecture](#-architecture)
- [🛠️ Installation](#-installation)
- [📥 Data Processing Workflow](#-data-processing-workflow)
- [🎯 Use Cases](#-use-cases)
- [⚠️ Privacy and limitations](#-privacy-and-limitations)
- [🤝 Contributing](#-contributing)

---

## 🚀 Quick Start

```bash
# Clone the repository
git clone https://github.com/SchBenedikt/face.git
cd face

# Install dependencies
pip install -r requirements.txt

# Set up the environment
python setup_env.py

# Launch the web interface
streamlit run app.py
```

If you use the included virtual environment, the `Makefile` provides the
same shortcuts: `make run` starts the app, `make test` runs the regression
suite, and `make check` runs the repository artifact guard.

**🎉 That's it!** Open your browser to `http://localhost:8501` and start exploring.

On an empty installation, choose **Add local images** or open **Import images**,
select images you are authorized to process, and start indexing. The completion
summary reports processed images and detected faces; then choose **Search
indexed faces** to try a local face search. The **Settings** checklist checks
storage and index readiness. The model check runs only when requested because
first use can download model weights.

The screenshots below were captured from the running application with an empty
local index; they show the first-run search screen and setup diagnostics.

![Face Search with an empty local index](docs/screenshots/first-run-empty-library.png)

![Setup and runtime diagnostics](docs/screenshots/settings-diagnostics.png)

By default, Streamlit binds to `127.0.0.1`, so the interface is available only
from the machine running it. Do not change `server.address` to a network-facing
address or expose the port through a proxy unless that deployment enables
the built-in OIDC gate below or supplies an equivalent authenticated and
authorized access layer for viewing, exporting, editing, and deleting biometric
data.

For a shared deployment, configure Streamlit OIDC in the ignored
`.streamlit/secrets.toml`, then set `FACE_AUTH_REQUIRED=1` and
`FACE_ALLOWED_EMAILS=alice@example.com,bob@example.com` in the server
environment. The app denies everyone if the allowlist is empty and allows only
an exact authenticated, provider-verified email match. Keep OIDC client secrets out of Git and
limit the deployment to trusted users. When authentication is enabled, the
authenticated email is recorded in identity-assignment audit events. Local
mode remains unauthenticated and should stay bound to localhost.

Minimal OIDC secrets configuration (replace every example value):

```toml
[auth]
redirect_uri = "https://face.example.com/oauth2callback"
cookie_secret = "replace-with-a-long-random-secret"
client_id = "your-oidc-client-id"
client_secret = "your-oidc-client-secret"
server_metadata_url = "https://identity.example.com/.well-known/openid-configuration"
```

### Performance and hardware

The app preserves the machine's CUDA visibility so a compatible GPU-enabled
DeepFace runtime can use the GPU. The default lightweight DeepFace install uses
ONNX Runtime; TensorFlow or PyTorch backends require their corresponding
DeepFace extras and compatible GPU libraries. Set `FACE_FORCE_CPU=1` before
launching the app to force CPU mode. CPU thread limits default to `1`, and can
be overridden with `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`NUMEXPR_NUM_THREADS`, or `OPENBLAS_NUM_THREADS`.

When the face detector or embedding preprocessing changes, the app marks old
vectors as incompatible and excludes them from similarity results. In **Batch
Face Processing**, run **Update All Images** for **Images and subfolders** and
for **Scraped Images** to rebuild the complete searchable index. During that
update, only already reprocessed images are searched. Collection and face
metadata record the model family/name/package version, detector settings,
preprocessing version, the 512-dimensional L2-normalized vector contract, and
the index schema version. Export a
portable ZIP with embeddings before upgrading the recognition runtime or
rebuilding an index if you need a recoverable snapshot.

Face IDs are derived from the normalized full image path and face index, so
files with the same name in different folders or formats do not collide. When
migrating an older index, run **Update All Images** for every indexed folder;
reprocessing replaces legacy rows for the same source path. Moving or renaming
an image creates new face IDs. After moving files, reprocess the new location
and use **Prune missing image records** in the library to remove stale rows;
person labels are carried over only when the old and new face boxes match
unambiguously.

## 🌟 What Makes This Special?

The application provides local face search over images you choose to index:

- **🧠 Face Search**: Buffalo_L embeddings from DeepFace-detected faces
- **⚡ Batch Processing**: Index new images or refresh a selected image directory
- **🎯 Search Filtering**: Adjustable cosine similarity threshold and result filters
- **🔍 Vector Search**: Similarity search across the locally indexed image collection
- **📊 Face Analysis**: Optional age, gender, emotion, and ethnicity estimates
- **🌐 Image Crawler**: Optional interactive image collection from websites
- **👥 Person Management**: Assign names to selected faces, review group suggestions before applying them, undo the last reviewed group, and avoid duplicate records with matching name and birth details
- **📦 Portable backups**: Export the current gallery page or whole index as a versioned ZIP. Original images and biometric embeddings are separate opt-in choices. Embeddings are required to restore a searchable index; restore accepts only a matching pipeline and refuses existing face IDs. ZIP downloads are capped at 128 MiB.

## 🎯 Key Features

### 🔍 **Advanced Search Engine**
- **Similarity Search**: Find faces similar to uploaded images
- **Result Filters**: Filter displayed results by cosine similarity, face size, or assigned name
- **Search Presets**: Balanced, High Precision, and High Recall adjust the cosine threshold and result count
- **Real-time Filtering**: Dynamic result filtering by similarity, size, and assigned name

### 🧠 **AI-Powered Analysis**
- **Facial Recognition**: Buffalo_L embeddings with RetinaFace-first detection and aligned face crops
- **Attribute Detection**: Age, gender, emotion, ethnicity analysis
- **Search Scores**: Cosine similarity is shown as a ranking score, not a match probability
- **Search Threshold**: Defaults to 0.40 cosine similarity; High Precision adds 0.15 and High Recall subtracts 0.10

### ⚡ **High-Performance Processing**
- **Batch Processing**: Process image directories in configurable batches
- **Incremental Updates**: Skip already indexed images or refresh a directory
- **Smart Caching**: Cache face thumbnails and selected image processing results
- **Local Index**: Keep embeddings and image paths in the configured local data directory

### 🧩 **People and grouping**
- **Identity groups**: Unlabeled faces are grouped by cosine similarity (Buffalo_L starting threshold: 0.35) and assigned only after review
- **Name management**: Assigning a name labels only the selected face; similar faces can be reviewed and assigned together from the groups page
- **Cosine similarity math**: ChromaDB's squared L2 distance is converted to cosine similarity correctly

### 🌐 **Data Collection & Management**
- **Web Scraping**: Optional interactive image crawler
- **Duplicate Detection**: Find image-file variants before indexing
- **Metadata Management**: Store image paths, face boxes, and assigned person names
- **Image Cleanup**: Find and remove duplicate image-file variants

## 🧠 Models and Search

### Face detection and embeddings

- DeepFace detection tries RetinaFace, MTCNN, and OpenCV first, retaining aligned crops for embeddings. Optional dlib and Haar detectors are fallbacks. This keeps the primary embedding path consistent when optional packages differ across machines.
- Face crops from DeepFace detectors are aligned and reused for both embedding extraction and the result preview.
- The active recognition pipeline extracts one 512-dimensional embedding per detected face using the model selected in **Settings**. Buffalo_L is the default; ArcFace is available for pose-heavy collections. Each index version includes its model, and switching models requires **Update All Images** before searching. The app does not mix vectors from different model spaces.
- Embeddings are unit-normalized and stored in the local ChromaDB collection. Search converts ChromaDB distances to cosine similarity and ranks indexed images.

### Face-search quality on diagnostic datasets

These measurements show how the tested pipeline ranked known identities on
public datasets. They are diagnostics, not a guarantee for another collection.
**Top-1** means the first result had the correct identity; **Top-5** means the
correct identity appeared among the first five. **Recall** is the share of
same-person pairs accepted at a threshold; **false-accept rate** is the share
of different-person pairs accepted. None of these values is the probability
that an individual search result is the same person. **AUC** summarizes how
well scores separate same-person and different-person pairs across thresholds;
**EER** is the point where false-accept and false-reject rates are equal.

| Dataset and task | Model / operating point | Measured result |
| --- | --- | --- |
| LFW retrieval sample: 299 embedded images, 62 identities, seed 2026 | Buffalo_L | Top-1 99.7% (1 error); Top-5 99.7% |
| Same LFW retrieval sample | FaceNet512 | Top-1 98.3% (5 errors); Top-5 99.3% |
| LFW pair comparison: 576 same-person and 43,975 different-person pairs | Buffalo_L, threshold 0.40 | Same-person recall 87.2%; 0 different-person accepts in this sample |
| Same LFW pairs | Buffalo_L, threshold 0.30 | Recall 95.5%; 10/43,975 different-person pairs accepted (0.023%) |
| Same LFW pairs | FaceNet512, threshold 0.60 | Recall 82.8%; 58/43,975 different-person pairs accepted (0.132%) |
| LFW sample: 299 images, 62 identities, seed 2026 | ArcFace | Top-1 98.0%; Top-5 99.3%. At threshold 0.40: recall 83.2%; false-accept rate 0.273% |
| CFP frontal/profile comparison: 995 valid pairs from 10 folds | ArcFace | AUC 0.861; EER 22.8%. At threshold 0.40: 110/499 same-person and 1/496 different-person pairs accepted |
| Same CFP pairs | Buffalo_L | AUC 0.796; EER 28.7%. At threshold 0.40: 1/499 same-person and 0/496 different-person pairs accepted |

The CFP sample requested 1,000 pairs (50 same-person and 50 different-person
pairs in each fold); embedding succeeded for 1,696 of 1,699 usable images.
The LFW sample favors Buffalo_L for this retrieval task. CFP shows a harder
pose-change case: at the tested 0.40 threshold, both models miss many genuine
pairs. Threshold 0.40 is therefore a starting setting supported by these
particular LFW diagnostics, not a universal or individually calibrated
confidence level. Image pairs share source images, so their errors are
correlated; the LFW sample is not the official cross-validated protocol.
These datasets do not establish performance for every age, demographic,
camera, pose, or user collection. Review results manually and do not use them
as identity proof or for high-stakes decisions.

An earlier LFW center-crop sample (299 images, seed 42) gave both models 99.3%
Top-1 retrieval. A separate 200-pair full-frame sample gave Buffalo_L 187/200
same-person accepts and 0/200 different-person accepts at threshold 0.30;
FaceNet512 gave 185/200 and 0/200 at 0.50. The crop and pair construction
differ from the table above, so these are supporting diagnostics only.

To repeat the matched retrieval comparison, install optional `scikit-learn`
and run `.venv/bin/python evaluate_face_search.py --lfw-people --max-images
300 --seed 2026`. Pair evaluation: `.venv/bin/python evaluate_lfw_pairs.py
--pairs-per-class 200`; specify `--thresholds` to inspect other operating
points. LFW downloads are cached outside the repository.

### Vector-search runtime

This benchmark isolates ChromaDB retrieval with synthetic 512-dimensional
vectors. Each size uses 100 queries requesting up to 50 neighbors. It does not
include image loading, face detection, or embedding generation, and random
vectors do not measure identity accuracy.

| Indexed vectors | Query latency p50 | Query latency p95 |
| ---: | ---: | ---: |
| 1,000 | 8.6 ms | 13.1 ms |
| 10,000 | 25.3 ms | 33.7 ms |
| 100,000 | 166.4 ms | 189.3 ms |

These are one-run local measurements and depend on hardware and storage. Repeat
them with `.venv/bin/python benchmark_vector_search.py` on the target machine.
Search covers only images indexed in this application's database; it does not
search the public web.

### Index updates

Changes to face detection, alignment, or embedding preprocessing create a new pipeline version. The app excludes older vectors until their source images are reprocessed. Before saving a pipeline change, **Settings** creates an embedding-inclusive backup and requires you to download it and confirm that you saved a copy outside the app data folder. The local archive is stored in `FACE_DATA_DIR/pipeline_backups` (or `data/pipeline_backups` by default) and contains sensitive biometric embeddings and metadata, but not original images. To recover the old index, switch back to the matching pipeline and restore the archive through **Face library → Restore a portable ZIP**. Reindexing is resumable: use **Batch processing → Update All Images** for each image directory.

Changing from FaceNet512 to Buffalo_L invalidates the old embeddings. Reprocess each image directory before searching. A saved, unchanged FaceNet512 default threshold of 0.65 migrates to Buffalo_L's 0.40 starting threshold; other saved thresholds are retained.

When reprocessing a face, existing person labels follow a one-to-one match between old and new boxes in the same image, using at least 0.35 IoU. This preserves names when detector ordering changes; unmatched or ambiguous labels are not transferred, and a reused face ID with a nonmatching box is logged as a warning.

These LFW diagnostics do not establish web-scale retrieval performance or a comparison with PimEyes. Search quality depends on the source images, face size, pose, lighting, and indexed collection.

A larger CFP diagnostic requested 50 same and 50 different pairs from each of 10 official folds (1,000 requested pairs). The current detection/embedding pipeline scored 995 pairs using 1,696 of 1,699 usable images. The table above reports its AUC, EER, and 0.40 operating-point results. On the matched 299-image LFW sample, ArcFace reached 98.0% Top-1 / 99.3% Top-5 retrieval; at 0.40 it had 83.2% same-person recall and a 0.273% different-person false-accept rate. The trade-off between pose robustness and frontal retrieval means these results do not support one model as best for every collection.

A controlled ArcFace preprocessing pilot sampled 10 same and 10 different pairs from each CFP fold (seed 20261123). On the same detections and 199 valid pairs, DeepFace's ArcFace-specific pixel normalization scored AUC 0.867 / EER 21.6%, while the current `base` normalization scored AUC 0.869 / EER 21.1%. At cosine 0.40, they accepted 21/99 and 26/99 genuine pairs, respectively, with 0/100 different pairs accepted by either. This nested pilot does not support changing ArcFace preprocessing; crop and pose handling remain the stronger areas to investigate. Its small pair sample does not establish deployment-wide false-accept rates.

Grouping thresholds also depend on the model. With ArcFace, the existing 0.35 threshold merged 62 identities into 35 groups, with only 6.8% pairwise precision and 16.9% different-person false pairs. At 0.55, pairwise precision was 100% with 64.8% recall, but produced 127 groups. Keep identity groups under review and do not reuse Buffalo_L's grouping threshold for ArcFace.

To repeat or expand that comparison, extract the CFP dataset and run `.venv/bin/python evaluate_cfp_pairs.py /path/to/cfp-dataset --pairs-per-class 50 --seed 20261123 --models Buffalo_L ArcFace --thresholds 0.30,0.35,0.40,0.45,0.50 --embedding-cache /path/to/cfp-embeddings.npz --output /path/to/cfp-results.json`. This samples 50 same and 50 different pairs from each official split and reports overall and per-fold verification metrics plus threshold operating points. Use `--pairs-per-class 0` for all 7,000 official pairs. The optional cache contains derived face embeddings; keep it local and remove it when no longer needed. Without the cache, the evaluator runs the app's detector/alignment path once per image and compares embeddings from each requested model.

## 🛠️ Installation

### Prerequisites
- **Python 3.11 or 3.12**. CI covers Ubuntu x86_64 on both versions; other operating systems and architectures are not currently release-tested.
- **8 GB RAM recommended** for small collections. Larger collections and model loading need more memory.
- **CPU is supported**. A compatible GPU runtime is optional and requires separately installed model backends.

### Quick Install
```bash
# Clone and setup
git clone https://github.com/SchBenedikt/face.git
cd face

# Create virtual environment
python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate

# Install dependencies (numpy 2, ChromaDB 1.x, DeepFace with ONNX backend)
pip install -r requirements.txt

# Optional: browser binaries for the web scraper
python -m playwright install chromium

# Optional: dlib-based detection and the CLI/live scripts
pip install -r requirements-optional.txt

# Initialize system
python setup_env.py
```

### Development tools
```bash
# Install the runtime and test dependencies
pip install -r requirements.txt pytest

# Run the regression suite and repository artifact guard
python -m pytest -q tests
python .github/scripts/check_repository_artifacts.py
```

The same checks run on pushes and pull requests through GitHub Actions.

## 📥 Data Processing Workflow

## 🔐 Local data deletion

The application stores indexed face embeddings, labels, thumbnails and recovery
archives locally. By default it has no sign-in; keep Streamlit bound to
localhost unless you enable OIDC access control above or provide an equivalent
authenticated and authorized layer. In **Settings → Privacy and local data**, you can permanently
delete indexed faces and biometric recovery archives. Select the source-image
option to also remove files referenced by the index and files in the app's
managed image folders. Images in directories outside the app's managed folders
are removed only when that option is selected. Use a separately saved backup
if you may need to recover the library later.

### Add and index images

1. Place images in `data/images` (or in `images` under the configured `FACE_DATA_DIR`).
2. Run `python fast_process.py` to index new images. Use `python fast_process.py --update` to reprocess that directory after changing the recognition pipeline.
3. To process scraped images or another directory, use **Batch Face Processing** in the Streamlit app, select the directory, and choose **Process New Images Only** or **Update All Images**.
4. Start the interface with `streamlit run app.py`, open **Face Search**, and upload an image containing a face.

The legacy `image-download.py` crawler is disabled because it does not enforce
the current network-safety rules. Use **Web import** in the Streamlit app. It
requires an explicit authorization confirmation, applies a finite image cap,
honors the entered hostname and its `robots.txt` rules, paces and caps outbound
requests per host, retries transient image failures with bounded backoff, and
blocks private or special-use network addresses. It
follows links and sitemap entries without guessing common directories. HTTP
and browser traffic is pinned to the validated public address to block DNS
rebinding. Each saved image records its source URL, collection time, and your
authorization confirmation; the record is also copied into the face index.
Only the exact hostname you enter is crawled; CDNs and other subdomains require
separate authorization and entry. The app records your confirmation but cannot
verify legal consent on its own.

### Remove duplicate image files

`clean_duplicates.py` reports byte-identical image files. It does not treat
similar filenames or resized variants as duplicates. Review the report first:

```bash
python clean_duplicates.py --dir data/images --report
```

To remove exact duplicates after review, add `--clean`. The command requires
typing `DELETE` unless you explicitly pass `--yes`; it archives indexed faces
and source images before cleanup and reconciles the local vector index.

In the app's **Duplicate manager**, each cleanup is previewed and the candidate
set is rechecked before removal. Indexed faces and their source images are
saved to a portable recovery archive first; use **Recovery archives → Restore**
to put them back into the local index. These archives contain biometric data
and stay under `FACE_DATA_DIR/duplicate_backups` until restored or manually
removed.

### Settings and data location

`config.py` defines the active detector order, Buffalo_L as the default model, the default search threshold (0.40), and the default group-suggestion threshold (0.35). Settings can select ArcFace, which uses a model-specific index version and a 0.55 group-suggestion starting threshold. `FACE_DATA_DIR` relocates the images and database together. The CLI batch processor handles `IMAGES_DIR`; use the app's batch page to update additional directories.

## 🎯 Use Cases

<table>
<tr>
<td width="50%">

### 🔬 **Research & Development**
- Computer vision research and algorithm development
- Retrieval experiments on a labeled dataset with documented metrics
- Academic projects and scientific papers
- AI model performance evaluation

### 📚 **Educational**
- Teaching computer vision and deep learning concepts
- Student projects and assignments
- AI/ML course demonstrations and workshops
- Technical training and skill development

</td>
<td width="50%">

### 🏢 **Professional**
- Digital asset management and organization
- Photo journalism and media production
- Historical photo analysis and archiving
- Photo archive prototypes using images you are authorized to process

</td>
</tr>
</table>

## 🏗️ Architecture

```
Streamlit UI → image loader and face detector → aligned face crop
            → Buffalo_L embedding → ChromaDB cosine-ranked search
```

This is a conceptual view of the runtime flow, not executable code. Image
crawling is a separate optional workflow. Search runs against the local
ChromaDB collection and indexed image paths.

### Core Components

- **`app.py`** - Streamlit entry point, shared authentication gate, stable navigation, and session-level actions
- **`app_pages/face_search.py`** and **`app_pages/search_results.py`** - Query upload, face selection, search controls, and ranked results
- **`app_pages/face_dialogs.py`**, **`app_pages/facial_analysis.py`**, and **`app_pages/components.py`** - Face details, identity review dialogs, optional attribute estimates, and shared UI components
- **`app_pages/face_library.py`**, **`app_pages/people.py`**, and **`app_pages/duplicates.py`** - Local library, reviewed identity groups, and duplicate cleanup
- **`app_pages/processing.py`** and **`app_pages/web_import.py`** - Local image intake, batch indexing, and authorized web imports
- **`app_pages/settings.py`** and **`app_pages/database_statistics.py`** - Pipeline settings, privacy controls, and index diagnostics
- **`face_recognition_engine.py`** - Face detection, aligned crops, and Buffalo_L embeddings
- **`vector_store.py`** - ChromaDB database management and similarity search
- **`image_quality_manager.py`** - Image quality checks used by cleanup workflows
- **`fast_process.py`** - High-performance batch processing engine

## 🤝 Contributing

We welcome contributions! Here's how to get started:

1. **Fork** the repository
2. **Create** a feature branch (`git checkout -b feature/AmazingFeature`)
3. **Commit** your changes (`git commit -m 'Add AmazingFeature'`)
4. **Push** to the branch (`git push origin feature/AmazingFeature`)
5. **Open** a Pull Request

### Development Guidelines
- Follow PEP 8 style guidelines
- Add comprehensive tests for new features
- Update documentation for any API changes
- Ensure backward compatibility

## 📚 Documentation

- **[Feature List](FEATURES.md)** - Detailed feature documentation
- **[Testing Guide](TESTING_GUIDE.md)** - Testing procedures and benchmarks
- **[Repository hygiene](docs/repository-hygiene.md)** - Artifact checks and coordinated history cleanup

## ⚠️ Privacy and limitations

- Images, face embeddings, names, and source metadata are stored under the configured local data directory. The default server bind is local-only. Shared deployments can require OIDC login plus an exact email allowlist with `FACE_AUTH_REQUIRED` and `FACE_ALLOWED_EMAILS`. The optional image crawler makes requests to external websites.
- The app has no built-in consent tracking, legal-compliance checks, or demographic-bias evaluation. You are responsible for deciding which images you may process and for following applicable rules.
- There is no automatic retention or expiry policy. Indexed records and managed source images remain until you delete them; separately exported or copied files must be removed where you stored them.
- The app does not send indexed images or embeddings to a project-operated cloud service. Model packages may download model files during setup, and web import contacts the URLs you enter. Review third-party model and website terms before use.
- Privacy settings can remove the local index, cached thumbnails, duplicate-file path/hash metadata, web-source provenance, derived embedding files, and local recovery archives. Source images are removed only when you select that option; external copies and manually exported archives are outside the app's control.
- Face search can return false matches and miss correct matches. Cosine similarity is a ranking score, not a probability or identity confirmation. Do not rely on it for high-stakes decisions.
- The app searches only its indexed local collection; it is not a public-web face search service.
- No formal accuracy or fairness benchmark is currently published for this project.

## 🚀 Roadmap

- [ ] **Real-time Processing**: Live camera integration and streaming
- [ ] **Mobile App**: iOS/Android companion applications
- [ ] **Cloud Deployment**: Docker containerization and cloud deployment
- [ ] **API Gateway**: RESTful API for third-party integrations
- [ ] **Advanced Analytics**: Enhanced reporting and visualization dashboard
- [ ] **Multi-language Support**: Interface internationalization

## 📏 Performance and Evaluation

This repository has LFW diagnostic measurements but no benchmark against PimEyes or a 75,000-face collection. The app searches images indexed in the local database. Runtime and retrieval quality depend on the hardware and collection; treat similarity scores as ranking signals and review matches manually.

To evaluate a local labeled collection, put images in one subdirectory per identity and run:

```bash
python evaluate_face_search.py data/demo_images
```

The report includes face-detection coverage, Top-1/Top-5 retrieval, and same-identity recall versus different-identity false-accept rate at selected cosine thresholds. The included 32-image sample returned 100% Top-1 and Top-5 retrieval. Images with zero or multiple detected faces are excluded from identity scoring. This small-data evaluation is not a substitute for an external benchmark.

## 🏆 Community & Stats

- **🍴 Active Development**: Contributing to open-source innovation
- **🐛 Issue Tracking**: Responsive maintenance and bug fixes
- **👥 Contributors**: Welcome developers of all skill levels

## 📄 License

There is currently no `LICENSE` file in this repository. The project has not
granted a license for reuse or redistribution; public availability should not
be treated as permission to copy or distribute the code. Check with the
repository owner before reusing it.

## 🙏 Acknowledgments

Special thanks to the amazing open-source community:

- **[DeepFace](https://github.com/serengil/deepface)** - Facial analysis framework
- **[Streamlit](https://streamlit.io/)** - Web application framework
- **[ChromaDB](https://www.trychroma.com/)** - Vector database for embeddings
- **[OpenCV](https://opencv.org/)** - Computer vision library

## 🌐 Community & Support

- **[GitHub Discussions](https://github.com/SchBenedikt/face/discussions)** - Ask questions and share ideas
- **[Issues](https://github.com/SchBenedikt/face/issues)** - Report bugs and request features
- **[Wiki](https://github.com/SchBenedikt/face/wiki)** - Comprehensive documentation

---

<div align="center">

**⭐ If this project helped you, please consider giving it a star! ⭐**

*Made with ❤️ for the Computer Vision and AI community*

[🔝 Back to Top](#-advanced-face-recognition-search-system)

</div>
