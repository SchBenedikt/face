#!/usr/bin/env python3
"""
Clear All Caches Tool

Clears all application caches after duplicate cleanup or other changes.
Fixes "Image not found" problems in the Streamlit frontend.

Usage:
    python3 scripts/clear_caches.py
"""

# Allow running as `python scripts/<this file>` from the repository root:
# the application modules live at the top level.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import json
import os
import sys
from pathlib import Path


def clear_vector_store_cache():
    """Clear Vector Store cache by creating reset marker"""
    try:
        cache_reset_file = Path("data/.cache_reset_marker")
        cache_reset_file.parent.mkdir(parents=True, exist_ok=True)
        cache_reset_file.write_text("cache_reset_requested")
        print("✅ Vector store cache reset marked")
        return True
    except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
        print(f"❌ Vector store cache reset error: {e}")
        return False


def clear_streamlit_cache():
    """Try to clear Streamlit cache"""
    try:
        # Delete Streamlit cache directory if exists
        streamlit_cache_dirs = [
            Path.home() / ".streamlit" / "cache",
            Path(".streamlit") / "cache",
            Path("cache"),
            Path(".cache")
        ]

        cleared = False
        for cache_dir in streamlit_cache_dirs:
            if cache_dir.exists():
                import shutil
                shutil.rmtree(cache_dir)
                print(f"✅ Streamlit cache directory deleted: {cache_dir}")
                cleared = True

        if not cleared:
            print("✅ No Streamlit cache directories found (already clean)")

        return True
    except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
        print(f"❌ Streamlit cache error: {e}")
        return False


def clear_system_caches():
    """Clear system level caches"""
    try:
        # Sync filesystem
        os.sync()
        print("✅ Filesystem cache synchronized")

        # Clear Python bytecode cache
        # Find and remove __pycache__ directories
        cache_dirs_removed = 0
        for pycache_dir in Path(".").rglob("__pycache__"):
            if pycache_dir.is_dir():
                import shutil
                shutil.rmtree(pycache_dir)
                cache_dirs_removed += 1

        if cache_dirs_removed > 0:
            print(f"✅ {cache_dirs_removed} __pycache__ directories removed")

        return True
    except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
        print(f"❌ System cache error: {e}")
        return False


def validate_metadata_consistency():
    """Check if metadata is consistent with actual files"""
    try:
        metadata_file = Path("data/images/image_metadata.json")
        if not metadata_file.exists():
            print("⚠️ No metadata file found")
            return True

        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        missing_files = []
        for file_path in metadata:
            if not Path(file_path).exists():
                missing_files.append(file_path)

        if missing_files:
            print(f"⚠️ {len(missing_files)} orphaned metadata entries found")
            print("💡 Run 'python3 repair_metadata.py --fix'")
            return False
        else:
            print("✅ Metadata is consistent")
            return True

    except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
        print(f"❌ Metadata validation error: {e}")
        return False


def main():
    print("🧹 Cache cleanup started")
    print("=" * 50)

    success_count = 0
    total_operations = 4

    # 1. Clear Vector Store Cache
    print("1️⃣ Vector store cache...")
    if clear_vector_store_cache():
        success_count += 1

    # 2. Clear Streamlit Cache
    print("\n2️⃣ Streamlit cache...")
    if clear_streamlit_cache():
        success_count += 1

    # 3. Clear System Caches
    print("\n3️⃣ System caches...")
    if clear_system_caches():
        success_count += 1

    # 4. Validate Metadata
    print("\n4️⃣ Metadata consistency...")
    if validate_metadata_consistency():
        success_count += 1

    # Summary
    print("\n" + "=" * 50)
    print("🎯 CACHE CLEANUP COMPLETE")
    print("=" * 50)
    print(f"✅ Successful: {success_count}/{total_operations} operations")

    if success_count == total_operations:
        print("\n🎉 All caches cleared successfully!")
        print("💡 Now reload the Streamlit page in your browser (F5 or Ctrl+R)")
        print("🔄 The 'Image not found' errors should be gone")
    else:
        print(f"\n⚠️ {total_operations - success_count} operation(s) failed")
        print("💡 Try reloading the Streamlit page anyway")

    print("\n📋 Next steps:")
    print("   1. Reload the Streamlit app (browser F5)")
    print("   2. If problems persist: restart Streamlit")
    print("   3. If problems persist: 'python3 repair_metadata.py'")

    return 0 if success_count == total_operations else 1


if __name__ == "__main__":
    sys.exit(main())
