#!/usr/bin/env python3
"""
Fast Batch Face Processing Script
Optimized for maximum speed with decent accuracy
"""

# Allow running as `python scripts/<this file>` from the repository root:
# the application modules live at the top level.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

# Import fast configuration
from face_core.fast_config import *

# Set up fast logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler('fast_processing.log')
    ]
)

logger = logging.getLogger(__name__)

def get_image_files_fast(directory: Path) -> list[Path]:
    """Fast image file discovery"""
    image_files = []
    for ext in SUPPORTED_FORMATS:
        image_files.extend(directory.rglob(f"*{ext}"))
        image_files.extend(directory.rglob(f"*{ext.upper()}"))
    return image_files


def _normalised_path(path) -> str:
    return str(Path(path).expanduser().resolve())


def processed_image_paths(vector_store) -> set:
    """Return the source paths that already have rows in the vector store."""
    processed = set()
    try:
        existing_data = vector_store.collection.get(include=['metadatas'])
        for metadata in existing_data.get('metadatas') or []:
            image_path = (metadata or {}).get('image_path')
            if image_path:
                processed.add(_normalised_path(image_path))
    except Exception as exc:  # noqa: BLE001 - processing can start without this check
        logger.warning(f"Could not read already processed images: {exc}")
    return processed


def filter_unprocessed_images(image_files: list[Path], processed_paths: set) -> list[Path]:
    """Keep files whose full path is new; equal file names in other folders stay."""
    return [path for path in image_files if _normalised_path(path) not in processed_paths]


def _file_content_hash(path: Path) -> str | None:
    """Return a SHA-256 digest of the file bytes, or None when unreadable."""
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError:
        return None
    return digest.hexdigest()


def filter_duplicate_images(
    image_files: list[Path], processed_paths: set | None = None
) -> tuple[list[Path], int]:
    """Keep one file per byte-identical image so duplicates are indexed once.

    An already indexed path is preferred, then the newest file, then the
    lexicographically first path. Unreadable files are kept so processing
    reports them. Returns the filtered files and the number skipped.
    """
    processed = {_normalised_path(path) for path in (processed_paths or set())}

    def rank(path: Path) -> tuple[int, float, str]:
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (0 if _normalised_path(path) in processed else 1, -mtime, str(path))

    hashes: dict[int, str | None] = {}
    chosen: dict[str, Path] = {}
    for path in image_files:
        content_hash = _file_content_hash(path)
        hashes[id(path)] = content_hash
        if content_hash is None:
            continue
        current = chosen.get(content_hash)
        if current is None or rank(path) < rank(current):
            chosen[content_hash] = path
    kept: list[Path] = []
    skipped = 0
    for path in image_files:
        content_hash = hashes[id(path)]
        if content_hash is not None and chosen.get(content_hash) is not path:
            skipped += 1
            continue
        kept.append(path)
    return kept, skipped


def _face_metadata(face_data: dict, image_path: str) -> dict:
    location = face_data["location"]
    metadata = {
        "image_path": image_path,
        "location": f"{location[0]},{location[1]},{location[2]},{location[3]}",
        "face_id": face_data["face_id"],
    }
    if face_data.get("quality_score") is not None:
        metadata["quality_score"] = float(face_data["quality_score"])
    detection_confidence = face_data.get("detection_confidence")
    if detection_confidence is not None:
        metadata["detection_confidence"] = float(detection_confidence)
    if face_data.get("quality_flags"):
        metadata["quality_flags"] = str(face_data["quality_flags"])
    for field in (
        "detection_backend", "detection_state", "alignment_state",
        "embedding_status", "embedding_trust", "recognition_state",
        "detected_but_unrecognized", "manual_confirmed",
    ):
        if face_data.get(field) is not None:
            metadata[field] = face_data[field]
    if face_data.get("landmarks") is not None:
        # ChromaDB metadata accepts only scalars; keep landmarks as JSON text.
        metadata["landmarks"] = json.dumps(face_data["landmarks"], default=str)
    return metadata


def _should_remove_existing_faces(result: dict) -> bool:
    """Only replace old rows after a successful no-face result or bad source."""
    if result.get("source_unreadable"):
        return True
    return "error" not in result and result.get("face_count", 0) == 0


def _maybe_assign_incrementally(vector_store, face_ids: list[str]) -> int:
    """Run opt-in incremental assignment for newly written faces."""
    if not face_ids:
        return 0
    try:
        from face_core.settings_store import load_settings

        if str(load_settings().get("incremental_assignment", "off")).lower() != "auto":
            return 0
        outcome = vector_store.assign_new_faces_incrementally(
            face_ids=face_ids, apply=True, actor="incremental_batch"
        )
        if not outcome.get("success"):
            logger.warning("Incremental assignment failed: %s", outcome.get("error"))
            return 0
        return int(outcome.get("assigned", 0))
    except Exception as exc:  # noqa: BLE001 - assignment must not break indexing
        logger.warning("Incremental assignment skipped: %s", exc)
        return 0


def _maybe_start_cluster_optimization(vector_store) -> bool:
    """Start background cluster optimization when the setting enables it."""
    try:
        from face_core.settings_store import load_settings

        mode = str(load_settings().get("cluster_optimization", "off")).lower()
        if mode not in {"review", "auto"}:
            return False
        from face_core.cluster_optimization_job import cluster_optimization_jobs

        job = cluster_optimization_jobs.start(
            vector_store,
            apply_auto=(mode == "auto"),
            apply_unassigned=False,
            reevaluate_unassigned=True,
        )
        return job is not None
    except Exception as exc:  # noqa: BLE001 - optimization must not break indexing
        logger.warning("Background cluster optimization not started: %s", exc)
        return False

def process_images_fast(update_existing=False):
    """Fast batch processing with minimal overhead"""
    
    print("🚀 FAST FACE PROCESSING MODE")
    if update_existing:
        print("🔄 DATABASE UPDATE MODE - Processing all images")
    print("="*50)
    
    # Find images
    image_files = get_image_files_fast(IMAGES_DIR)
    total_images = len(image_files)
    
    if total_images == 0:
        print(f"❌ No images found in {IMAGES_DIR}")
        return
    
    # Import face engine with fast config
    from face_core.face_recognition_engine import FaceRecognitionEngine
    from face_core.vector_store import FaceVectorStore
    
    # Initialize with fast settings
    face_engine = FaceRecognitionEngine()
    vector_store = FaceVectorStore()
    processed_images = processed_image_paths(vector_store)

    # Byte-identical copies are the same image; indexing every copy would
    # store the same face twice and put duplicate photos into review groups.
    image_files, duplicate_count = filter_duplicate_images(
        image_files, processed_images
    )
    if duplicate_count:
        print(f"⏭️ Skipping {duplicate_count} duplicate image file(s) with identical content")

    # Filter already processed images if not updating. Compare full paths:
    # equal file names in different folders are different images.
    if not update_existing:
        print("🔍 Checking for already processed images...")
        original_count = len(image_files)
        image_files = filter_unprocessed_images(image_files, processed_images)
        skipped = original_count - len(image_files)
        
        if skipped > 0:
            print(f"⏭️ Skipping {skipped} already processed images")
        
        total_images = len(image_files)
        if total_images == 0:
            print("✅ All images already processed!")
            return
    else:
        total_images = len(image_files)
    
    print(f"📁 Processing {total_images} images")
    print(f"⚙️ Batch size: {BATCH_SIZE}")
    print(f"🔧 Model: {face_engine.primary_model} (fast mode)")
    if update_existing:
        print("🔄 Update mode: Will replace existing face data")
    print()
    
    # Process in batches
    total_faces = 0
    total_processed = 0
    total_no_faces = 0
    total_errors = 0
    start_time = time.time()
    
    num_batches = (total_images - 1) // BATCH_SIZE + 1
    
    for batch_num in range(num_batches):
        batch_start = time.time()
        start_idx = batch_num * BATCH_SIZE
        end_idx = min(start_idx + BATCH_SIZE, total_images)
        batch_files = image_files[start_idx:end_idx]
        
        print(f"🔄 Batch {batch_num + 1}/{num_batches}: Processing {len(batch_files)} images...")
        
        # Process batch
        results = face_engine.process_images_batch(batch_files, max_workers=1)
        
        # Collect results
        face_ids = []
        embeddings = []
        metadatas = []
        batch_faces = 0
        batch_errors = 0
        
        for result in results:
            image_name = Path(result.get('image_path', 'unknown')).name
            
            if "error" not in result and result.get("face_count", 0) > 0:
                total_processed += 1
                face_count = result["face_count"]
                batch_faces += face_count
                
                print(f"  ✅ {image_name} → {face_count} face(s)")
                
                unembedded = []
                for face_data in result["faces"]:
                    if face_data.get("embedding") is None:
                        unembedded.append(face_data)
                        continue
                    face_ids.append(face_data["face_id"])
                    embeddings.append(face_data["embedding"])
                    metadatas.append(_face_metadata(face_data, result["image_path"]))
                vector_store.replace_detected_faces(result["image_path"], unembedded)

            elif "error" in result:
                batch_errors += 1
                total_errors += 1
                error_msg = result.get('error', 'Unknown error')
                print(f"  ❌ {image_name} → ERROR: {error_msg}")
                
            else:
                total_processed += 1
                total_no_faces += 1
                print(f"  ℹ️ {image_name} → No faces detected (file kept)")
        
        # Add to database. add_face_embeddings_batch replaces existing rows for
        # the same image, so update mode no longer scans the whole collection.
        if face_ids:
            added_count = vector_store.add_face_embeddings_batch(face_ids, embeddings, metadatas)
            total_faces += added_count
            print(f"  💾 Wrote {added_count} faces to database")
            incremental_assigned = _maybe_assign_incrementally(vector_store, face_ids)
            if incremental_assigned:
                print(f"  🏷️ Assigned {incremental_assigned} new face(s) to known people")

        if update_existing:
            # Preserve old rows when model/runtime processing failed. Remove
            # them only after a valid no-face result or a corrupt source file.
            for result in results:
                if _should_remove_existing_faces(result):
                    vector_store.delete_faces_by_image_path(result["image_path"])
        
        # Batch timing
        batch_time = time.time() - batch_start
        avg_time_per_image = batch_time / len(batch_files)
        
        print(f"  ⏱️ Batch completed in {batch_time:.1f}s ({avg_time_per_image:.1f}s/image)")
        print()
    
    # Final statistics
    total_time = time.time() - start_time
    avg_time_per_image = total_time / total_images if total_images > 0 else 0
    
    print("🎉 PROCESSING COMPLETE!")
    print("="*50)
    print(f"📊 Total Images: {total_images}")
    print(f"✅ Successfully Processed: {total_processed}")
    print(f"👥 Total Faces Found: {total_faces}")
    print(f"ℹ️ Images without faces kept: {total_no_faces}")
    print(f"❌ Errors: {total_errors}")
    print(f"⏱️ Total Time: {total_time:.1f}s")
    print(f"🚀 Average per Image: {avg_time_per_image:.1f}s")
    
    if total_processed > 0:
        success_rate = (total_processed / total_images) * 100
        avg_faces_per_image = total_faces / total_processed
        print(f"📈 Success Rate: {success_rate:.1f}%")
        print(f"👤 Avg Faces per Image: {avg_faces_per_image:.2f}")


def process_images_streamlit(
    update_existing=False,
    progress_callback=None,
    status_callback=None,
    directory_path=None,
):
    """Process one explicit image directory without mutating shared globals."""
    try:
        target_directory = Path(directory_path or IMAGES_DIR).expanduser().resolve()
        image_files = get_image_files_fast(target_directory)
        total_images = len(image_files)
        
        if total_images == 0:
            return {"success": False, "message": f"No images found in {target_directory}"}
        
        # Import face engine with fast config
        from face_core.face_recognition_engine import FaceRecognitionEngine
        from face_core.vector_store import FaceVectorStore
        
        # Initialize with fast settings
        face_engine = FaceRecognitionEngine()
        vector_store = FaceVectorStore()
        
        if status_callback:
            status_callback(f"🔍 Found {total_images} images in {target_directory}")
        processed_images = processed_image_paths(vector_store)

        # Byte-identical copies are the same image; indexing every copy would
        # store the same face twice and put duplicate photos into review groups.
        image_files, duplicate_count = filter_duplicate_images(
            image_files, processed_images
        )
        if duplicate_count and status_callback:
            status_callback(
                f"⏭️ Skipping {duplicate_count} duplicate image file(s) with identical content"
            )
        
        # Filter already processed images if not updating. Compare full paths:
        # equal file names in different folders are different images.
        if not update_existing:
            original_count = len(image_files)
            image_files = filter_unprocessed_images(image_files, processed_images)
            skipped = original_count - len(image_files)
            
            if skipped > 0 and status_callback:
                status_callback(f"⏭️ Skipping {skipped} already processed images")
            
            total_images = len(image_files)
            if total_images == 0:
                return {"success": True, "message": "All images already processed!", "faces_added": 0}
        else:
            total_images = len(image_files)
        
        # Process in batches; the batch size is editable on the Settings page.
        try:
            from face_core.settings_store import load_settings
            batch_size = int(load_settings()["batch_size"])
        except Exception:  # noqa: BLE001 - fall back to the static config
            batch_size = BATCH_SIZE

        total_faces = 0
        total_processed = 0
        total_no_faces = 0
        total_errors = 0
        failed_images = []
        stale_removed = 0
        total_incremental_assigned = 0
        start_time = time.time()
        
        num_batches = (total_images - 1) // batch_size + 1
        
        for batch_num in range(num_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, total_images)
            batch_files = image_files[start_idx:end_idx]
            
            if progress_callback:
                progress_percent = ((batch_num + 1) / num_batches) * 100
                progress_callback(min(100, int(progress_percent)))
            
            if status_callback:
                status_callback(f"🔄 Batch {batch_num + 1}/{num_batches}: Processing {len(batch_files)} images...")
            
            # Process batch
            results = face_engine.process_images_batch(batch_files, max_workers=1)
            
            # Collect results
            face_ids = []
            embeddings = []
            metadatas = []
            batch_faces = 0
            batch_errors = 0
            
            for result in results:
                if "error" not in result and result.get("face_count", 0) > 0:
                    total_processed += 1
                    face_count = result["face_count"]
                    batch_faces += face_count
                    
                    unembedded = []
                    for face_data in result["faces"]:
                        if face_data.get("embedding") is None:
                            unembedded.append(face_data)
                            continue
                        face_ids.append(face_data["face_id"])
                        embeddings.append(face_data["embedding"])
                        metadatas.append(_face_metadata(face_data, result["image_path"]))
                    vector_store.replace_detected_faces(result["image_path"], unembedded)
                        
                elif "error" in result:
                    batch_errors += 1
                    total_errors += 1
                    image_path = result.get("image_path", "unknown")
                    failed_images.append({
                        "image_path": image_path,
                        "name": Path(image_path).name,
                        "error": result.get("error", "Unknown error"),
                    })
                else:
                    total_processed += 1
                    total_no_faces += 1
            
            # Add to database; the vector store replaces rows for the same path.
            if face_ids:
                added_count = vector_store.add_face_embeddings_batch(face_ids, embeddings, metadatas)
                total_faces += added_count
                total_incremental_assigned += _maybe_assign_incrementally(
                    vector_store, face_ids
                )

            if update_existing:
                for result in results:
                    if _should_remove_existing_faces(result):
                        # A corrupt or successfully faceless image must not keep
                        # stale rows. Runtime/model failures preserve old rows.
                        stale_removed += vector_store.delete_faces_by_image_path(
                            result["image_path"]
                        )

        if update_existing:
            # Prune only this job's source tree; other indexed directories may
            # be outside it and must not be affected by this operation.
            stale_removed += vector_store.prune_missing_faces(target_directory)
        
        optimization_started = _maybe_start_cluster_optimization(vector_store)

        # Final statistics
        total_time = time.time() - start_time
        
        result = {
            "success": True,
            "total_images": len(image_files),
            "processed": total_processed,
            "faces_added": total_faces,
            "no_faces": total_no_faces,
            "errors": total_errors,
            "failed_images": failed_images,
            "stale_removed": stale_removed,
            "incremental_assigned": total_incremental_assigned,
            "cluster_optimization_started": optimization_started,
            "processing_time": total_time,
            "update_mode": update_existing
        }
        
        return result
        
    except Exception as e:  # noqa: BLE001 - reported to the caller as a result dict
        return {"success": False, "message": f"Error during processing: {e!s}"}

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Fast face processing")
    parser.add_argument("--update", action="store_true", help="Update existing database entries")
    parser.add_argument("--unique", action="store_true", help="Show unique images explanation")
    args = parser.parse_args()
    
    if args.unique:
        print("📋 UNIQUE IMAGES EXPLANATION")
        print("="*50)
        print("'Unique images' is the number of distinct images in the database, based on:")
        print("• Unique file paths")
        print("• Image-content hashes used for duplicate detection")
        print("• One image can contain multiple faces")
        print("• Face count is not the same as unique image count")
        print()
        print("Example:")
        print("• 100 unique images with 2 faces each = 200 faces in the database")
        print("• 50 unique images with 1 face each = 50 faces in the database")
        sys.exit(0)
    
    try:
        process_images_fast(update_existing=args.update)
    except KeyboardInterrupt:
        print("\n⚠️ Processing interrupted by user")
    except Exception as e:  # noqa: BLE001 - top-level CLI handler reports and exits via main flow
        print(f"\n❌ Error during processing: {e}")
        logger.error(f"Fast processing failed: {e}")
