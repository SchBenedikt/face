#!/usr/bin/env python3
"""Embed Face Search into your own Python application (library usage).

Run from the repository root after setup::

    .venv/bin/python examples/embed_in_your_app.py ~/Pictures/holidays ~/Pictures/portrait.jpg

Behaviour: index every image in the first folder, then search for the face
in the second image and print the ranked hits. Data ends up in ./data
(or $FACE_DATA_DIR) — the same index the Streamlit UI uses.

No model tuning needed: detection, alignment, Buffalo_L embeddings and the
0.40 cosine threshold are the project's tuned defaults.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from face_service import FaceService  # noqa: E402


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    photo_dir, query_image = argv[1], argv[2]

    faces = FaceService()  # tuned defaults; data in ./data (or $FACE_DATA_DIR)
    results = faces.index_directory(photo_dir)
    indexed = sum(r.faces_indexed for r in results)
    print(f"Indexed {indexed} face(s) from {len(results)} image(s).")

    hits = faces.search_by_image(query_image, limit=5)
    if not hits:
        print("No similar indexed faces above the threshold.")
        return 0
    for hit in hits:
        who = hit.person_name or "(unnamed)"
        print(f"{hit.score:.2f}  {who}  {hit.image_path}  [{hit.face_id}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
