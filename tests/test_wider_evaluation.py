"""Tests for WIDER FACE detection annotation parsing and matching."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_wider_detection.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_wider_detection", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_wider_annotation_parser_and_iou_matching(tmp_path):
    module = _load_script()
    annotations = tmp_path / "wider.txt"
    annotations.write_text(
        "0--Parade/0_Parade.jpg\n"
        "2\n"
        "10 20 40 50 0 0 0 0 0 0\n"
        "100 100 10 10 0 0 0 0 0 0\n",
        encoding="utf-8",
    )
    parsed = module.parse_wider_annotations(annotations)
    boxes = parsed["0--Parade/0_Parade.jpg"]
    assert boxes == [(10.0, 20.0, 50.0, 70.0), (100.0, 100.0, 110.0, 110.0)]

    # One matching detection and one false positive.
    tp, fp = module._match_image([(10.0, 20.0, 50.0, 70.0), (0.0, 0.0, 5.0, 5.0)], boxes, 0.5)
    assert tp == 1 and fp == 1


def test_wider_detection_evaluation_with_fake_engine(tmp_path):
    module = _load_script()
    images_dir = tmp_path / "images" / "0--Parade"
    images_dir.mkdir(parents=True)
    Image.new("RGB", (200, 200), (120, 120, 120)).save(
        images_dir / "0_Parade.jpg", format="JPEG"
    )
    annotations = tmp_path / "wider.txt"
    annotations.write_text(
        "0--Parade/0_Parade.jpg\n1\n10 10 60 60 0 0 0 0 0 0\n", encoding="utf-8"
    )

    class FakeEngine:
        def detect_faces(self, image):
            return [(10, 70, 70, 10)]  # top, right, bottom, left -> matches box

    result = module.evaluate_wider_detection(
        tmp_path, annotations, engine=FakeEngine(), progress=False
    )
    assert result["images_processed"] == 1
    assert result["true_positives"] == 1
    assert result["false_positives"] == 0
    assert result["recall"] == 1.0
    assert result["precision"] == 1.0
    assert result["size_buckets"]["large"]["recall"] == 1.0
