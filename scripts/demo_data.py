#!/usr/bin/env python3
"""Seed clearly synthetic demo data so anybody can explore the UI.

Creates six drawn "portrait" images (3 fictional people x 2 photos) under
``<FACE_DATA_DIR>/images/demo-portraits/`` and indexes them with demo names
and deterministic embeddings (same person = similar vectors), so the face
library, People page and group suggestions have content without any
personal photos.

Usage:
    python scripts/demo_data.py [--force]

Re-running is safe: files are regenerated deterministically and index rows
are upserted by stable face id. Remove the demo again in the app via
**Settings -> Privacy and local data**, or by deleting the
``demo-portraits`` folder and re-indexing.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running as `python scripts/demo_data.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw

PEOPLE = [
    {
        "first": "Ada",
        "last": "Example",
        "skin": (242, 199, 171),
        "hair": (92, 58, 32),
        "hair_style": "long",
        "shirt": (38, 128, 124),
        "background": (226, 240, 238),
        "seed": 101,
    },
    {
        "first": "Grace",
        "last": "Example",
        "skin": (198, 134, 94),
        "hair": (30, 28, 30),
        "hair_style": "short",
        "shirt": (139, 44, 63),
        "background": (246, 232, 228),
        "seed": 202,
    },
    {
        "first": "Alan",
        "last": "Example",
        "skin": (232, 183, 145),
        "hair": (168, 160, 140),
        "hair_style": "short",
        "shirt": (44, 62, 110),
        "background": (228, 235, 246),
        "seed": 303,
    },
]

WIDTH, HEIGHT = 480, 560
# Face box (top, right, bottom, left) matching the drawn head below.
HEAD_BOX = (110, 335, 335, 145)


def draw_portrait(person: dict, variant: int) -> Image.Image:
    """Draw a simple, friendly synthetic portrait (deterministic per variant)."""
    bg = tuple(min(255, c + (variant * 7)) for c in person["background"])
    image = Image.new("RGB", (WIDTH, HEIGHT), bg)
    draw = ImageDraw.Draw(image)
    # Decorative circles in the background.
    for cx, cy, r in ((60, 90, 46), (420, 130, 34), (400, 470, 58), (70, 480, 30)):
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=tuple(min(255, c + 12) for c in bg))

    skin, hair, shirt = person["skin"], person["hair"], person["shirt"]
    # Shoulders / shirt.
    draw.rounded_rectangle([70, 405, 410, 570], radius=60, fill=shirt)
    # Neck.
    draw.rectangle([215, 320, 265, 420], fill=tuple(max(0, c - 18) for c in skin))
    # Ears.
    draw.ellipse([128, 215, 158, 275], fill=skin)
    draw.ellipse([322, 215, 352, 275], fill=skin)
    # Head.
    draw.ellipse([145, 110, 335, 335], fill=skin)
    # Hair.
    if person["hair_style"] == "long":
        draw.rectangle([132, 130, 168, 380], fill=hair)
        draw.rectangle([312, 130, 348, 380], fill=hair)
        draw.pieslice([138, 78, 342, 250], start=180, end=360, fill=hair)
        if variant == 1:  # bun variant for the second photo
            draw.ellipse([205, 48, 275, 118], fill=hair)
    else:
        draw.pieslice([140, 84, 340, 238], start=180, end=360, fill=hair)
        draw.rectangle([140, 150, 340, 185], fill=hair)
    # Brows, eyes, nose, smile, cheeks.
    dark = (45, 38, 36)
    draw.line([185, 205, 218, 200], fill=dark, width=5)
    draw.line([262, 200, 295, 205], fill=dark, width=5)
    draw.ellipse([192, 220, 208, 236], fill=dark)
    draw.ellipse([272, 220, 288, 236], fill=dark)
    draw.line([240, 238, 234, 268, 248, 272], fill=tuple(max(0, c - 40) for c in skin), width=4)
    if variant == 0:
        draw.arc([205, 262, 275, 312], start=15, end=165, fill=(150, 70, 60), width=5)
    else:
        draw.arc([210, 258, 270, 306], start=10, end=170, fill=(150, 70, 60), width=7)
    cheek = tuple(min(255, c + 18) for c in skin)
    draw.ellipse([168, 258, 196, 280], fill=cheek)
    draw.ellipse([284, 258, 312, 280], fill=cheek)
    return image


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Seed synthetic demo portraits and index rows.")
    parser.add_argument("--force", action="store_true", help="regenerate images even if they exist")
    args = parser.parse_args(argv)

    import numpy as np

    import face_core.config as config
    from face_core.face_recognition_engine import build_face_id
    from face_core.vector_store import FaceVectorStore

    demo_dir = config.IMAGES_DIR / "demo-portraits"
    demo_dir.mkdir(parents=True, exist_ok=True)

    face_ids: list[str] = []
    embeddings: list = []
    metadatas: list[dict] = []

    for person in PEOPLE:
        rng = np.random.default_rng(person["seed"])
        base = rng.normal(size=512).astype(np.float32)
        base /= np.linalg.norm(base)
        full_name = f'{person["first"]} {person["last"]}'
        person_id = f"demo-{person['first'].lower()}"
        for variant in (0, 1):
            filename = f'{person["first"].lower()}-portrait-{variant + 1}.jpg'
            target = demo_dir / filename
            if args.force or not target.exists():
                draw_portrait(person, variant).save(target, quality=90)
            embedding = (base + rng.normal(scale=0.015, size=512)).astype(np.float32)
            embedding /= np.linalg.norm(embedding)
            face_id = build_face_id(target, 0)
            top, right, bottom, left = HEAD_BOX
            face_ids.append(face_id)
            embeddings.append(embedding)
            metadatas.append(
                {
                    "image_path": str(target.resolve()),
                    "location": f"{top},{right},{bottom},{left}",
                    "face_id": face_id,
                    "person_id": person_id,
                    "first_name": person["first"],
                    "middle_names": "",
                    "last_name": person["last"],
                    "full_name": full_name,
                    "birth_date": "",
                    "birth_place": "",
                    "notes": "Synthetic demo portrait (scripts/demo_data.py)",
                }
            )
    store = FaceVectorStore()
    added = store.add_face_embeddings_batch(face_ids, embeddings, metadatas)
    print(f"Demo data ready: {added} face(s) indexed from {len(PEOPLE)} fictional people.")
    print(f"Images: {demo_dir}")
    print("Start the app with ./start.sh (Windows: start.bat), or remove the demo")
    print("in the app via Settings -> Privacy and local data.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
