"""Tests for local pair-dataset protocol parsing and template scoring."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "evaluate_pair_datasets.py"


def _load_script():
    spec = importlib.util.spec_from_file_location("evaluate_pair_datasets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_agedb_protocol_parser(tmp_path):
    module = _load_script()
    (tmp_path / "img").mkdir()
    for name in ("a.jpg", "b.jpg", "c.jpg", "d.jpg"):
        (tmp_path / "img" / name).write_bytes(b"x")
    pairs = tmp_path / "agedb.txt"
    pairs.write_text("img/a.jpg img/b.jpg 1\nimg/c.jpg img/d.jpg 0\n", encoding="utf-8")

    parsed, unresolved = module.parse_agedb_pairs(tmp_path, pairs)

    assert unresolved == 0
    assert len(parsed) == 2
    assert parsed[0][2] == 1
    assert parsed[0][0][0].name == "a.jpg"
    assert parsed[1][2] == 0


def test_lfw_style_parser_supports_calfw_cplfw_layout(tmp_path):
    module = _load_script()
    for name, index in (("Alice", 1), ("Alice", 2), ("Bob", 1)):
        directory = tmp_path / "Alice" if name == "Alice" else tmp_path / "Bob"
        directory.mkdir(exist_ok=True)
        (directory / f"{name}_{index:04d}.jpg").write_bytes(b"x")
    pairs = tmp_path / "pairs.txt"
    pairs.write_text(
        "Alice 1 2\nAlice 1 Bob 1\nbad line here extra tokens\n",
        encoding="utf-8",
    )

    parsed, unresolved = module.parse_lfw_style_pairs(tmp_path, pairs)

    assert len(parsed) == 2
    assert unresolved == 1
    assert parsed[0][2] == 1
    assert parsed[0][0][0].name == "Alice_0001.jpg"
    assert parsed[0][1][0].name == "Alice_0002.jpg"
    assert parsed[1][2] == 0


def test_ijb_template_parser_and_template_scoring(tmp_path):
    module = _load_script()
    (tmp_path / "imgs").mkdir()
    for name in ("a1.jpg", "a2.jpg", "b1.jpg"):
        (tmp_path / "imgs" / name).write_bytes(b"x")
    templates = tmp_path / "templates.csv"
    templates.write_text(
        "template_id,image_path,subject_id\n"
        "TA,imgs/a1.jpg,1\n"
        "TA,imgs/a2.jpg,1\n"
        "TB,imgs/b1.jpg,2\n",
        encoding="utf-8",
    )
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("template1,template2,label\nTA,TA,1\nTA,TB,0\n", encoding="utf-8")

    parsed, unresolved = module.parse_ijb_pairs(tmp_path, pairs, templates)

    assert unresolved == 0
    assert len(parsed) == 2
    assert len(parsed[0][0]) == 2

    a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    vectors = {
        tmp_path / "imgs" / "a1.jpg": a,
        tmp_path / "imgs" / "a2.jpg": a,
        tmp_path / "imgs" / "b1.jpg": b,
    }
    labels, scores, skipped = module.score_pairs(parsed, vectors)
    assert skipped == 0
    assert labels.tolist() == [1, 0]
    assert scores[0] == 1.0
    assert scores[1] == 0.0


def test_manifest_parser_supports_json_and_missing_files(tmp_path):
    module = _load_script()
    (tmp_path / "a.jpg").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    manifest = tmp_path / "pairs.json"
    manifest.write_text(
        '[{"left": "a.jpg", "right": "b.jpg", "label": 1},'
        ' {"left": "a.jpg", "right": "missing.jpg", "label": 0}]',
        encoding="utf-8",
    )

    parsed, unresolved = module.parse_manifest_pairs(tmp_path, manifest)

    assert len(parsed) == 1
    assert unresolved == 1
    assert parsed[0][2] == 1
