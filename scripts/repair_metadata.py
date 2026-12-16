#!/usr/bin/env python3
"""
Metadata Repair Tool

Repairs metadata after duplicate deletion.
Removes orphaned entries for files that no longer exist.

Usage:
    python3 scripts/repair_metadata.py                 # show report
    python3 scripts/repair_metadata.py --fix           # repair metadata
    python3 scripts/repair_metadata.py --dir "path"    # other directory
"""

# Allow running as `python scripts/<this file>` from the repository root:
# the application modules live at the top level.
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))

import argparse
import json
import sys
from pathlib import Path


def repair_metadata(image_dir: str, fix: bool = False) -> dict:
    """
    Repair the metadata file after duplicate deletion

    Args:
        image_dir: path to the image directory
        fix: whether to actually perform the repair

    Returns:
        statistics about the repair
    """
    image_path = Path(image_dir)
    metadata_file = image_path / "image_metadata.json"

    if not metadata_file.exists():
        return {"error": f"Metadata file not found: {metadata_file}"}

    # Load metadata
    try:
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
    except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
        return {"error": f"Error loading metadata: {e}"}

    # Check which files exist
    existing_files = []
    missing_files = []

    print(f"🔍 Checking {len(metadata)} metadata entries...")

    for file_path in metadata:
        physical_path = Path(file_path)
        if physical_path.exists():
            existing_files.append(file_path)
        else:
            missing_files.append(file_path)

    stats = {
        "total_entries": len(metadata),
        "existing_files": len(existing_files),
        "missing_files": len(missing_files),
        "missing_examples": missing_files[:10]  # first 10 as examples
    }

    if fix and missing_files:
        # Create backup
        backup_file = metadata_file.with_suffix('.json.backup_repair')
        try:
            with open(backup_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            print(f"✅ Backup created: {backup_file}")
        except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
            return {"error": f"Error creating backup: {e}"}

        # Remove missing files from metadata
        for missing_file in missing_files:
            del metadata[missing_file]

        # Save repaired metadata
        try:
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, indent=2, ensure_ascii=False)
            stats["repaired"] = True
            print(f"✅ Metadata repaired: {len(missing_files)} orphaned entries removed")
        except Exception as e:  # noqa: BLE001 - CLI utility: report the error and continue
            return {"error": f"Error saving: {e}"}

    return stats


def main():
    parser = argparse.ArgumentParser(
        description='Repair metadata after duplicate cleanup',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python3 scripts/repair_metadata.py                    # show problem report
  python3 scripts/repair_metadata.py --fix              # repair metadata
  python3 scripts/repair_metadata.py --dir "images/"    # other directory

This tool fixes the problem:
  ERROR:utils:Image file does not exist: [file]

That happens when:
  • duplicates were deleted (physical files gone)
  • but metadata still references the deleted files
  • face recognition tries to access non-existing files
        """
    )

    parser.add_argument(
        '--dir',
        default='data/images',
        help='image directory (default: data/images)'
    )

    parser.add_argument(
        '--fix',
        action='store_true',
        help='actually repair the metadata (otherwise report only)'
    )

    args = parser.parse_args()

    print(f"🔧 Metadata repair for: {args.dir}")
    print("=" * 50)

    # Perform repair
    stats = repair_metadata(args.dir, fix=args.fix)

    if "error" in stats:
        print(f"❌ {stats['error']}")
        return 1

    # Show statistics
    print("📊 Metadata analysis:")
    print(f"   • Total entries: {stats['total_entries']}")
    print(f"   • Existing files: {stats['existing_files']}")
    print(f"   • Missing files: {stats['missing_files']}")

    if stats['missing_files'] > 0:
        print("\n⚠️ Problem found:")
        print(f"   {stats['missing_files']} metadata entries reference deleted files")

        if stats['missing_examples']:
            print("\n📋 Examples of missing files:")
            for example in stats['missing_examples'][:5]:
                filename = Path(example).name
                print(f"   • {filename}")
            if len(stats['missing_examples']) > 5:
                print(f"   ... and {len(stats['missing_examples']) - 5} more")

        if args.fix:
            if stats.get('repaired'):
                print("\n✅ REPAIR SUCCESSFUL")
                print(f"   • {stats['missing_files']} orphaned entries removed")
                print("   • Metadata file cleaned up")
                print("   • Face recognition errors should be gone")
            else:
                print("\n❌ Repair failed")
        else:
            print("\n💡 To run the repair:")
            print(f"   python3 {sys.argv[0]} --fix --dir \"{args.dir}\"")
    else:
        print("\n✅ No problems found!")
        print("   All metadata entries reference existing files")

    return 0


if __name__ == "__main__":
    sys.exit(main())
