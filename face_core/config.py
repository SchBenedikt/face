"""
Configuration settings for the Face Recognition Application
"""
import os
from pathlib import Path

# Base paths
BASE_DIR = Path(__file__).resolve().parents[1]

# Optional .env in the project root. Real environment variables take
# precedence, and a missing/unreadable file simply leaves the defaults intact.
try:
    from dotenv import load_dotenv
    load_dotenv(BASE_DIR / ".env")
except Exception:  # noqa: BLE001 - optional convenience, never a startup blocker
    pass

# FACE_DATA_DIR lets tests (and multi-instance setups) keep user data outside
# the code directory without changing the defaults.
DATA_DIR = Path(os.environ.get("FACE_DATA_DIR", BASE_DIR / "data")).expanduser()
IMAGES_DIR = DATA_DIR / "images"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
SCRAPED_DIR = DATA_DIR / "scraped"

# Create directories if they don't exist
for directory in [DATA_DIR, IMAGES_DIR, EMBEDDINGS_DIR, SCRAPED_DIR]:
    try:
        directory.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"Warning: Could not create directory {directory}: {exc}")

# Face recognition settings
FACE_RECOGNITION_MODEL = "cnn"  # "hog" (faster) or "cnn" (more accurate)
FACE_RECOGNITION_TOLERANCE = 0.6
MIN_FACE_SIZE = (30, 30)  # Allow smaller faces
MAX_FACE_SIZE = (None, None)  # No face-size limit – maximum quality

# Model comparison:
# HOG: faster, fewer resources, good for real time
# CNN: more accurate, more resources, better quality

# Vector database settings
VECTOR_DB_PATH = str(DATA_DIR / "face_vectors.db")
COLLECTION_NAME = "face_embeddings"
SIMILARITY_THRESHOLD = 0.40  # Buffalo_L threshold from the identity-balanced LFW sample

# Reviewed identity groups use Buffalo_L scores; keep the threshold aligned
# with the measured LFW operating point and require user confirmation.
FACE_GROUPING_THRESHOLD = float(os.environ.get("FACE_GROUPING_THRESHOLD", "0.45"))
FACE_GROUPING_MARGIN = float(os.environ.get("FACE_GROUPING_MARGIN", "0.04"))
# Weak mutual edges may sit this far below the core threshold. They only
# attach an unambiguous singleton to a dense core (or pair two exclusive
# singletons) and never merge two cores, inspired by Immich's density core
# rule with minFaces. Calibrated operating point: core 0.45, weak 0.36.
FACE_GROUPING_WEAK_MARGIN = float(os.environ.get("FACE_GROUPING_WEAK_MARGIN", "0.09"))
# Legacy auto-assignment API stays conservative; the UI requires review.
FACE_AUTO_ASSIGN_THRESHOLD = float(os.environ.get("FACE_AUTO_ASSIGN_THRESHOLD", "0.68"))
FACE_AUTO_ASSIGN_AMBIGUITY_MARGIN = 0.05

# Face Recognition Quality Settings - Enhanced for better accuracy
FACE_EMBEDDING_MODEL = "Buffalo_L"  # Default; ArcFace is selectable for pose-heavy collections
# Retained for compatibility with older integrations. The active pipeline uses
# one model selected in Settings; it does not combine these candidates.
FACE_EMBEDDING_MODELS = ["Buffalo_L", "Facenet512", "ArcFace", "VGG-Face", "Facenet"]
# Bump this whenever the detector, crop or embedding preprocessing changes.
# Similarity comparisons across pipeline versions are not meaningful.
EMBEDDING_PIPELINE_VERSION = "buffalo-l-retinaface-aligned-rgb-base-exif-v8"
# Auto mode prefers SCRFD when its local ONNX model is available and falls
# back to RetinaFace otherwise.  MTCNN and OpenCV Haar produced false faces on
# maps, charts, logos and documents when RetinaFace found nothing; they remain
# available only when explicitly selected or configured as secondary detector.
FACE_DETECTION_BACKENDS = ["scrfd", "retinaface"]
# Deprecated compatibility flags; the active pipeline uses DeepFace-aligned
# crops, base preprocessing, and cosine search regardless of these values.
FACE_PREPROCESSING_ENABLED = False
FACE_QUALITY_VALIDATION = False
FACE_SIMILARITY_ALGORITHM = "cosine"
FACE_ENSEMBLE_WEIGHTING = False
FACE_ALIGNMENT_ENABLED = True

# Advanced similarity settings
ENSEMBLE_SIMILARITY_WEIGHTS = {
    'cosine': 0.5,
    'euclidean': 0.25, 
    'correlation': 0.15,
    'angular': 0.1
}

# Model performance settings
EMBEDDING_CACHE_SIZE = 1000  # Cache embeddings for faster processing
BATCH_PROCESSING_ENABLED = True
PARALLEL_MODEL_EXTRACTION = False  # Set to False to avoid memory issues

# Scraping settings
MAX_IMAGES_PER_SITE = 100  # Conservative finite cap for web imports.
SUPPORTED_IMAGE_FORMATS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']
DEFAULT_SCRAPING_SITES = [
    'https://example.com',  # Add safe example sites
]

# Duplicate detection
ENABLE_DUPLICATE_DETECTION = True
DUPLICATE_HASH_ALGORITHM = "md5"  # md5, sha1, sha256

# Streamlit settings
PAGE_TITLE = "Face Recognition Search"
PAGE_ICON = "🔍"
LAYOUT = "wide"

# Performance settings
BATCH_SIZE = 32
MAX_WORKERS = 4
# The active Buffalo_L model produces 512 values per face.
EMBEDDING_DIMENSION = 512

# UI settings
# 24 thumbnails per page keeps the first render fast and readable; the
# results view offers a "show all" toggle for smaller result sets.
RESULTS_PER_PAGE = 24
THUMBNAIL_SIZE = (240, 240)  # 240px is enough for the overview and much faster
