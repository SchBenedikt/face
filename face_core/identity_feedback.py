"""User feedback about face identities ("same person" / "different people").

The user can teach the grouping without retraining the embedding model:

* **same person** feedback becomes a *must-link* constraint: the faces stay
  together in one reviewed group, even when their similarity is low.
* **different people** feedback becomes a *cannot-link* constraint: the faces
  are never grouped together again, even when their similarity is high.

Feedback is stored locally as JSON inside the data directory
(``identity_feedback.json``, next to the vector index). New feedback for the
same face pair replaces the earlier opposite statement, so the user's latest
decision wins. The file never contains embeddings or images.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import face_core.config as config

FEEDBACK_FILENAME = "identity_feedback.json"
FEEDBACK_VERSION = 1
MAX_EVENTS = 1000

Pair = Tuple[str, str]
_LOCK = threading.RLock()


def feedback_path() -> Path:
    """Default feedback file next to the data directory's settings."""
    return Path(config.DATA_DIR) / FEEDBACK_FILENAME


def feedback_path_for_db(db_path: str | Path) -> Path:
    """Feedback file stored alongside the given ChromaDB path."""
    return Path(db_path).expanduser().resolve().parent / FEEDBACK_FILENAME


def _empty() -> Dict[str, Any]:
    return {"version": FEEDBACK_VERSION, "same": [], "different": [], "events": []}


def _pair_key(first: Any, second: Any) -> Optional[Pair]:
    a, b = str(first or "").strip(), str(second or "").strip()
    if not a or not b or a == b:
        return None
    return (a, b) if a < b else (b, a)


def _coerce_pairs(raw: Any) -> Set[Pair]:
    pairs: Set[Pair] = set()
    if not isinstance(raw, (list, tuple)):
        return pairs
    for entry in raw:
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            key = _pair_key(entry[0], entry[1])
            if key:
                pairs.add(key)
    return pairs


def _read_raw(path: Path) -> Dict[str, Any]:
    data = _empty()
    try:
        if not path.exists():
            return data
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return data
        data["same"] = [list(pair) for pair in sorted(_coerce_pairs(raw.get("same")))]
        data["different"] = [
            list(pair) for pair in sorted(_coerce_pairs(raw.get("different")))
        ]
        events = raw.get("events")
        data["events"] = events[-MAX_EVENTS:] if isinstance(events, list) else []
    except Exception:  # noqa: BLE001 - unreadable feedback must not break grouping
        return _empty()
    return data


def _write_raw(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle_fd, temporary = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(handle_fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_feedback(path: Optional[str | Path] = None) -> Dict[str, Any]:
    """Return persisted feedback with pairs as sorted tuples.

    Result keys: ``same`` (list of pairs), ``different`` (list of pairs),
    ``events`` (recent user decisions, newest last) and ``counts``.
    """
    target = Path(path) if path is not None else feedback_path()
    raw = _read_raw(target)
    same = sorted(_coerce_pairs(raw.get("same")))
    different = sorted(_coerce_pairs(raw.get("different")))
    # A pair can never be both same and different; the stored sets are already
    # disjoint, but keep the invariant even for hand-edited files.
    same = [pair for pair in same if pair not in set(different)]
    return {
        "same": same,
        "different": different,
        "events": list(raw.get("events", [])),
        "counts": {"same": len(same), "different": len(different)},
    }


def _apply_pairs(
    path: Optional[str | Path],
    verdict: str,
    pairs: Iterable[Pair],
    *,
    face_ids: List[str],
    source: str,
    actor: str,
) -> Dict[str, Any]:
    target = Path(path) if path is not None else feedback_path()
    clean_pairs = {pair for pair in pairs if pair}
    with _LOCK:
        raw = _read_raw(target)
        same = _coerce_pairs(raw.get("same"))
        different = _coerce_pairs(raw.get("different"))
        if verdict == "same":
            different -= clean_pairs
            same |= clean_pairs
        else:
            same -= clean_pairs
            different |= clean_pairs
        raw["same"] = [list(pair) for pair in sorted(same)]
        raw["different"] = [list(pair) for pair in sorted(different)]
        events = raw.get("events") if isinstance(raw.get("events"), list) else []
        now = datetime.now().isoformat()
        events.append({
            "verdict": verdict,
            "face_ids": sorted(set(str(face_id) for face_id in face_ids if str(face_id))),
            "pair_count": len(clean_pairs),
            "at": now,
            "source": str(source or "manual")[:64],
            "actor": str(actor or "local-user")[:254],
        })
        raw["events"] = events[-MAX_EVENTS:]
        raw["version"] = FEEDBACK_VERSION
        _write_raw(target, raw)
    return {
        "verdict": verdict,
        "face_count": len({str(face_id) for face_id in face_ids if str(face_id)}),
        "pairs_added": len(clean_pairs),
        "same_pairs": len(same),
        "different_pairs": len(different),
    }


def record_same(
    face_ids: Iterable[str],
    *,
    source: str = "review_groups",
    actor: str = "local-user",
    path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Teach the system that all given faces show the same person."""
    unique = sorted({str(face_id).strip() for face_id in face_ids if str(face_id).strip()})
    pairs = {
        key
        for index, first in enumerate(unique)
        for second in unique[index + 1:]
        if (key := _pair_key(first, second)) is not None
    }
    return _apply_pairs(
        path, "same", pairs, face_ids=unique, source=source, actor=actor
    )


def record_different(
    face_ids: Iterable[str],
    *,
    source: str = "review_groups",
    actor: str = "local-user",
    path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Teach the system that none of the given faces show the same person."""
    unique = sorted({str(face_id).strip() for face_id in face_ids if str(face_id).strip()})
    pairs = {
        key
        for index, first in enumerate(unique)
        for second in unique[index + 1:]
        if (key := _pair_key(first, second)) is not None
    }
    return _apply_pairs(
        path, "different", pairs, face_ids=unique, source=source, actor=actor
    )


def record_different_between(
    face_ids_a: Iterable[str],
    face_ids_b: Iterable[str],
    *,
    source: str = "review_groups",
    actor: str = "local-user",
    path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Teach the system that each face of A differs from each face of B."""
    group_a = sorted({str(face_id).strip() for face_id in face_ids_a if str(face_id).strip()})
    group_b = sorted({str(face_id).strip() for face_id in face_ids_b if str(face_id).strip()})
    pairs = {
        key
        for first in group_a
        for second in group_b
        if (key := _pair_key(first, second)) is not None
    }
    return _apply_pairs(
        path,
        "different",
        pairs,
        face_ids=sorted(set(group_a) | set(group_b)),
        source=source,
        actor=actor,
    )


def clear_feedback(path: Optional[str | Path] = None) -> bool:
    """Delete all learned feedback. Returns True when no file is left."""
    target = Path(path) if path is not None else feedback_path()
    with _LOCK:
        try:
            target.unlink(missing_ok=True)
        except OSError:
            return False
    return not target.exists()


def remove_face_ids(
    face_ids: Iterable[str],
    path: Optional[str | Path] = None,
) -> int:
    """Remove all feedback constraints that mention deleted faces.

    Returns the number of removed pairs. The feedback file is updated
    atomically; an unreadable or missing file is left untouched.
    """
    deleted = {str(face_id) for face_id in face_ids if str(face_id)}
    if not deleted:
        return 0
    target = Path(path) if path is not None else feedback_path()
    if not target.is_file():
        return 0
    with _LOCK:
        raw = _read_raw(target)
        if not raw:
            return 0
        removed = 0
        for verdict in ("same", "different"):
            pairs = _coerce_pairs(raw.get(verdict))
            kept = {pair for pair in pairs if not (set(pair) & deleted)}
            removed += len(pairs) - len(kept)
            raw[verdict] = [list(pair) for pair in sorted(kept)]
        events = raw.get("events") if isinstance(raw.get("events"), list) else []
        raw["events"] = [
            event for event in events
            if not (set(str(value) for value in (event.get("face_ids") or [])) & deleted)
        ]
        raw["version"] = FEEDBACK_VERSION
        _write_raw(target, raw)
    return removed
