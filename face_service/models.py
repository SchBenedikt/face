"""Data-transfer objects returned by the face service.

These plain dataclasses are the *only* shapes integrating applications need
to know. Embeddings are deliberately never exposed: face embeddings are
biometric data, so search/index results contain ids, paths, boxes and
scores only.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class FaceBox:
    """Face bounding box in ``(top, right, bottom, left)`` image coordinates."""

    top: int
    right: int
    bottom: int
    left: int

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.top, self.right, self.bottom, self.left)

    def to_dict(self) -> dict[str, int]:
        return {"top": self.top, "right": self.right, "bottom": self.bottom, "left": self.left}

    @classmethod
    def parse(cls, value: Any) -> FaceBox | None:
        """Accept stored forms: ``"t,r,b,l"`` string, dict, or 4-sequence."""
        if value is None:
            return None
        try:
            if isinstance(value, dict):
                return cls(int(value["top"]), int(value["right"]), int(value["bottom"]), int(value["left"]))
            if isinstance(value, str):
                parts = [part.strip() for part in value.split(",")]
                if len(parts) != 4:
                    return None
                return cls(*(int(float(part)) for part in parts))  # type: ignore[arg-type]
            top, right, bottom, left = value
            return cls(int(top), int(right), int(bottom), int(left))
        except (KeyError, TypeError, ValueError):
            return None


@dataclass(frozen=True)
class IndexResult:
    """Outcome of indexing one image (also per-image entries of a batch)."""

    image_path: str
    faces_detected: int = 0
    faces_indexed: int = 0
    error: str | None = None
    faces_unembedded: int = 0
    detection_diagnostics: dict[str, Any] | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def to_dict(self) -> dict[str, Any]:
        data = {
            "image_path": self.image_path,
            "faces_detected": self.faces_detected,
            "faces_indexed": self.faces_indexed,
            "faces_unembedded": self.faces_unembedded,
            "error": self.error,
        }
        if self.detection_diagnostics:
            data["detection_diagnostics"] = self.detection_diagnostics
        return data


@dataclass(frozen=True)
class SearchHit:
    """One ranked search result. ``score`` is cosine similarity, *not* a probability."""

    face_id: str
    image_path: str
    score: float
    person_name: str | None = None
    person_id: str | None = None
    box: FaceBox | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_id": self.face_id,
            "image_path": self.image_path,
            "score": self.score,
            "person_name": self.person_name,
            "person_id": self.person_id,
            "box": self.box.to_dict() if self.box else None,
        }

    @classmethod
    def from_store_row(cls, row: dict[str, Any]) -> SearchHit:
        metadata = row.get("metadata") or {}
        score = row.get("similarity", row.get("ranking_score", row.get("cosine_similarity", 0.0)))
        name = metadata.get("full_name") or metadata.get("person_name") or None
        return cls(
            face_id=str(row.get("face_id", "")),
            image_path=str(metadata.get("image_path", "")),
            score=float(score),
            person_name=str(name) if name else None,
            person_id=str(metadata["person_id"]) if metadata.get("person_id") else None,
            box=FaceBox.parse(metadata.get("location")),
        )


@dataclass(frozen=True)
class SearchPage:
    """One page of search hits plus completeness metadata."""

    hits: tuple[SearchHit, ...] = ()
    offset: int = 0
    limit: int = 0
    has_more: bool = False
    complete: bool = False
    candidate_cap_reached: bool = False
    scanned_candidates: int = 0
    collection_size: int = 0
    error: str | None = None

    def metadata(self) -> dict[str, Any]:
        return {
            "offset": self.offset,
            "limit": self.limit,
            "returned": len(self.hits),
            "has_more": self.has_more,
            "complete": self.complete,
            "candidate_cap_reached": self.candidate_cap_reached,
            "scanned_candidates": self.scanned_candidates,
            "collection_size": self.collection_size,
            "error": self.error,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "hits": [hit.to_dict() for hit in self.hits],
            "page": self.metadata(),
        }


@dataclass(frozen=True)
class FaceRecord:
    """A stored face as returned by listing/lookup calls (no embedding)."""

    face_id: str
    image_path: str = ""
    person_name: str | None = None
    person_id: str | None = None
    box: FaceBox | None = None
    added_at: str | None = None
    quality_score: float | None = None
    detection_confidence: float | None = None
    quality_flags: str | None = None
    detection_state: str | None = None
    embedding_status: str | None = None
    recognition_state: str | None = None
    manual_confirmed: bool = False
    landmarks: list[list[float]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "face_id": self.face_id,
            "image_path": self.image_path,
            "person_name": self.person_name,
            "person_id": self.person_id,
            "box": self.box.to_dict() if self.box else None,
            "added_at": self.added_at,
            "quality_score": self.quality_score,
            "detection_confidence": self.detection_confidence,
            "quality_flags": self.quality_flags,
            "detection_state": self.detection_state,
            "embedding_status": self.embedding_status,
            "recognition_state": self.recognition_state,
            "manual_confirmed": self.manual_confirmed,
            "landmarks": self.landmarks,
        }

    @classmethod
    def from_store_row(cls, row: dict[str, Any]) -> FaceRecord:
        metadata = row.get("metadata") or row
        # Gallery rows may flatten metadata next to face_id; handle both.
        if "image_path" not in metadata and "image_path" in row:
            metadata = row
        name = metadata.get("full_name") or metadata.get("person_name") or None
        landmarks = None
        raw_landmarks = metadata.get("landmarks")
        if raw_landmarks:
            try:
                import json

                parsed = json.loads(raw_landmarks) if isinstance(raw_landmarks, str) else raw_landmarks
                if isinstance(parsed, list):
                    landmarks = [
                        [float(point[0]), float(point[1])]
                        for point in parsed
                        if isinstance(point, (list, tuple)) and len(point) >= 2
                    ] or None
            except (TypeError, ValueError):
                landmarks = None
        try:
            quality_score = float(metadata["quality_score"]) if metadata.get("quality_score") is not None else None
        except (TypeError, ValueError):
            quality_score = None
        try:
            confidence = float(metadata["detection_confidence"]) if metadata.get("detection_confidence") is not None else None
        except (TypeError, ValueError):
            confidence = None
        return cls(
            face_id=str(row.get("face_id") or metadata.get("face_id", "")),
            image_path=str(metadata.get("image_path", "")),
            person_name=str(name) if name else None,
            person_id=str(metadata["person_id"]) if metadata.get("person_id") else None,
            box=FaceBox.parse(metadata.get("location")),
            added_at=str(metadata["added_at"]) if metadata.get("added_at") else None,
            quality_score=quality_score,
            detection_confidence=confidence,
            quality_flags=str(metadata["quality_flags"]) if metadata.get("quality_flags") else None,
            detection_state=str(metadata["detection_state"]) if metadata.get("detection_state") else None,
            embedding_status=str(metadata["embedding_status"]) if metadata.get("embedding_status") else None,
            recognition_state=str(metadata["recognition_state"]) if metadata.get("recognition_state") else None,
            manual_confirmed=bool(metadata.get("manual_confirmed", False)),
            landmarks=landmarks,
        )


@dataclass(frozen=True)
class HealthStatus:
    """Machine-readable health/compatibility report (HTTP ``GET /health``)."""

    ok: bool
    faces: int = 0
    images: int = 0
    model: str | None = None
    pipeline_version: str | None = None
    reindex_required: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "faces": self.faces,
            "images": self.images,
            "model": self.model,
            "pipeline_version": self.pipeline_version,
            "reindex_required": self.reindex_required,
        }


def _stable_cluster_id(parts: list[str]) -> str:
    import hashlib

    digest = hashlib.sha1(",".join(sorted(parts)).encode("utf-8")).hexdigest()[:12]
    return f"cluster_{digest}"


PERSON_METADATA_FIELDS = (
    "full_name",
    "first_name",
    "middle_names",
    "last_name",
    "birth_date",
    "birth_place",
    "notes",
)


@dataclass(frozen=True)
class PersonRecord:
    """A named person known to the index (from ``get_all_persons``)."""

    person_id: str
    full_name: str
    face_count: int = 0
    hidden: bool = False
    first_name: str = ""
    middle_names: str = ""
    last_name: str = ""
    birth_date: str = ""
    birth_place: str = ""
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "person_id": self.person_id,
            "full_name": self.full_name,
            "first_name": self.first_name,
            "middle_names": self.middle_names,
            "last_name": self.last_name,
            "birth_date": self.birth_date,
            "birth_place": self.birth_place,
            "notes": self.notes,
            "face_count": self.face_count,
            "hidden": self.hidden,
        }

    @classmethod
    def from_store_row(cls, row: dict[str, Any]) -> PersonRecord:
        name = row.get("full_name") or row.get("person_name") or ""
        if not name:
            parts = [
                str(row.get(key) or "").strip()
                for key in ("first_name", "middle_names", "last_name")
            ]
            name = " ".join(part for part in parts if part)
        return cls(
            person_id=str(row.get("person_id", "")),
            full_name=name or "Unknown person",
            face_count=int(row.get("face_count") or len(row.get("face_ids") or []) or 0),
            hidden=bool(row.get("hidden", False)),
            first_name=str(row.get("first_name") or ""),
            middle_names=str(row.get("middle_names") or ""),
            last_name=str(row.get("last_name") or ""),
            birth_date=str(row.get("birth_date") or ""),
            birth_place=str(row.get("birth_place") or ""),
            notes=str(row.get("notes") or ""),
        )


@dataclass(frozen=True)
class FaceCluster:
    """A group of (usually unnamed) faces believed to show the same person.

    Clusters are *suggestions* for review (Immich-style grouping): they are
    derived from cosine similarity at a threshold and are never applied
    automatically. Sorting is by ``size`` descending by default in the
    service layer.
    """

    cluster_id: str
    faces: tuple[FaceRecord, ...] = ()
    mean_similarity: float | None = None
    min_similarity: float | None = None
    suggested_person_id: str | None = None
    suggested_person_name: str | None = None
    suggested_similarity: float | None = None

    @property
    def face_ids(self) -> list[str]:
        return [face.face_id for face in self.faces]

    @property
    def size(self) -> int:
        return len(self.faces)

    def to_dict(self) -> dict[str, Any]:
        suggested = None
        if self.suggested_person_id is not None:
            suggested = {
                "person_id": self.suggested_person_id,
                "full_name": self.suggested_person_name,
                "similarity": self.suggested_similarity,
            }
        return {
            "cluster_id": self.cluster_id,
            "face_ids": self.face_ids,
            "faces": [face.to_dict() for face in self.faces],
            "size": self.size,
            "mean_similarity": self.mean_similarity,
            "min_similarity": self.min_similarity,
            "suggested_person": suggested,
        }

    @classmethod
    def from_store_group(cls, group: dict[str, Any]) -> FaceCluster:
        faces = tuple(
            FaceRecord.from_store_row(
                {"face_id": entry.get("face_id", ""), "metadata": entry.get("metadata") or {}}
            )
            for entry in (group.get("faces") or [])
        )
        if not faces:  # fall back to bare face_ids
            faces = tuple(FaceRecord(face_id=str(fid)) for fid in (group.get("face_ids") or []))
        suggestion = group.get("suggested_person") or {}
        return cls(
            cluster_id=_stable_cluster_id([face.face_id for face in faces]),
            faces=faces,
            mean_similarity=float(group["mean_similarity"]) if group.get("mean_similarity") is not None else None,
            min_similarity=float(group["min_similarity"]) if group.get("min_similarity") is not None else None,
            suggested_person_id=str(suggestion["person_id"]) if suggestion.get("person_id") else None,
            suggested_person_name=str(suggestion["full_name"]) if suggestion.get("full_name") else None,
            suggested_similarity=float(suggestion["similarity"]) if suggestion.get("similarity") is not None else None,
        )


@dataclass(frozen=True)
class EmbeddingCluster:
    """Result of stateless clustering: indices into the submitted vectors."""

    cluster_id: str
    indices: tuple[int, ...] = ()

    @property
    def size(self) -> int:
        return len(self.indices)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cluster_id": self.cluster_id,
            "indices": list(self.indices),
            "size": self.size,
        }

    @classmethod
    def from_indices(cls, indices: list[int]) -> EmbeddingCluster:
        return cls(
            cluster_id=_stable_cluster_id([str(i) for i in indices]),
            indices=tuple(indices),
        )
