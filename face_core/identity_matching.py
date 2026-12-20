"""Multi-prototype identity matching and prototype selection.

A person is represented by several diverse, high-quality reference faces
(prototypes) instead of one averaged centroid. Matching blends the best
individual similarity, the top-k prototype mean and the centroid similarity,
so a single unusual reference cannot absorb unrelated faces and a new pose
can still match one reference view.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence

import numpy as np

from face_core.similarity import normalise_embedding

DEFAULT_MAX_PROTOTYPES = 5
TOP_K = 3
WEIGHT_TOP1 = 0.40
WEIGHT_TOP_K = 0.35
WEIGHT_CENTROID = 0.25
# Low-quality faces stay in the library and can still match, but they do not
# become reference prototypes while at least one reliable face exists.
MIN_PROFILE_QUALITY = 0.35


def profile_selection_indices(
    raw_qualities: Sequence[Any],
    *,
    min_quality: float = MIN_PROFILE_QUALITY,
) -> List[int]:
    """Return indices eligible for prototype selection.

    Rows without stored quality metadata stay eligible (old indexes). If no
    face passes the quality floor, all faces stay eligible instead of losing
    the profile completely.
    """
    eligible: List[int] = []
    for index, value in enumerate(raw_qualities):
        if value is None:
            eligible.append(index)
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            eligible.append(index)
            continue
        if not np.isfinite(number) or number >= float(min_quality):
            eligible.append(index)
    return eligible or list(range(len(raw_qualities)))


def _unit(vector: Any) -> np.ndarray:
    return normalise_embedding(vector)


def _safe_quality_weight(value: Any) -> float:
    """Clamp a stored quality value to 0.05..1.0; bad/missing uses 1.0."""
    if value is None:
        return 1.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 1.0
    if not np.isfinite(number):
        return 1.0
    return max(0.05, min(1.0, number))


def select_prototypes(
    face_ids: Sequence[str],
    embeddings: Sequence[Any],
    qualities: Sequence[float] | None = None,
    *,
    max_prototypes: int = DEFAULT_MAX_PROTOTYPES,
) -> List[int]:
    """Return indices of diverse, quality-weighted reference embeddings.

    The highest-quality face is selected first. Each following prototype
    maximises ``diversity * quality_weight`` where diversity is the distance
    (``1 - cosine``) to the closest already-selected prototype. This is a
    quality-weighted farthest-point (max-min) selection.
    """
    count = min(len(face_ids), len(embeddings))
    if count == 0 or max_prototypes <= 0:
        return []
    vectors = [_unit(embedding) for embedding in embeddings[:count]]
    valid = [
        index for index, vector in enumerate(vectors)
        if vector.size > 0 and np.all(np.isfinite(vector)) and np.any(vector)
    ]
    if not valid:
        return []
    # Legacy rows may contain a different embedding dimension. Select the
    # dominant dimension deterministically instead of crashing in np.stack.
    dimension_counts: Dict[int, int] = {}
    first_seen: Dict[int, int] = {}
    for position, index in enumerate(valid):
        dimension = int(vectors[index].shape[0])
        dimension_counts[dimension] = dimension_counts.get(dimension, 0) + 1
        first_seen.setdefault(dimension, position)
    dominant_dimension = max(
        dimension_counts,
        key=lambda value: (dimension_counts[value], -first_seen[value]),
    )
    valid = [
        index for index in valid
        if int(vectors[index].shape[0]) == dominant_dimension
    ]
    weights = np.array(
        [
            _safe_quality_weight(qualities[index])
            if qualities is not None and index < len(qualities)
            else 1.0
            for index in range(count)
        ],
        dtype=np.float32,
    )
    # Deterministic start: highest quality, then lowest index.
    first = max(valid, key=lambda index: (float(weights[index]), -index))
    selected = [first]
    selected_vectors = np.stack([vectors[first]])
    remaining = [index for index in valid if index != first]
    limit = min(int(max_prototypes), len(valid))
    while len(selected) < limit and remaining:
        matrix = np.stack([vectors[index] for index in remaining]).astype(np.float32)
        similarity = np.clip(matrix @ selected_vectors.T, -1.0, 1.0)
        closest = np.max(similarity, axis=1)
        diversity = np.clip(1.0 - closest, 0.0, 2.0)
        gains = diversity * weights[remaining]
        best_position = int(np.argmax(gains))
        chosen = remaining.pop(best_position)
        selected.append(chosen)
        selected_vectors = np.vstack([selected_vectors, vectors[chosen]])
    return selected


def match_person(
    query_embedding: Any,
    prototypes: Sequence[Any],
    centroid: Any | None = None,
    *,
    top_k: int = TOP_K,
) -> Dict[str, Any]:
    """Score one query embedding against a multi-prototype identity.

    Returns raw cosine similarities and a blended score clipped to the app's
    0..1 ranking scale. The score is a ranking signal, not a probability.
    """
    query = _unit(query_embedding)
    query_valid = (
        query.size > 0 and np.all(np.isfinite(query)) and bool(np.any(query))
    )
    prototype_vectors: List[np.ndarray] = []
    if query_valid:
        for item in prototypes:
            vector = _unit(item)
            if (
                vector.shape == query.shape
                and np.all(np.isfinite(vector))
                and np.any(vector)
            ):
                prototype_vectors.append(vector)
    if not query_valid or not prototype_vectors:
        return {
            "score": 0.0,
            "top1": None,
            "top_k_mean": None,
            "centroid": None,
            "prototype_mean": None,
            "prototype_similarities": [],
        }
    matrix = np.stack(prototype_vectors).astype(np.float32)
    similarities = np.clip(matrix @ query, -1.0, 1.0)
    ordered = np.sort(similarities)[::-1]
    top1 = float(ordered[0])
    top_k_mean = float(np.mean(ordered[: max(1, min(int(top_k), ordered.size))]))
    prototype_mean = float(np.mean(ordered))
    centroid_similarity = prototype_mean
    if centroid is not None:
        centroid_vector = _unit(centroid)
        if (
            centroid_vector.shape == query.shape
            and np.all(np.isfinite(centroid_vector))
            and np.any(centroid_vector)
        ):
            centroid_similarity = float(np.clip(np.dot(query, centroid_vector), -1.0, 1.0))
    blended = (
        WEIGHT_TOP1 * top1
        + WEIGHT_TOP_K * top_k_mean
        + WEIGHT_CENTROID * centroid_similarity
    )
    return {
        "score": float(np.clip(blended, 0.0, 1.0)),
        "top1": top1,
        "top_k_mean": top_k_mean,
        "centroid": centroid_similarity,
        "prototype_mean": prototype_mean,
        "prototype_similarities": [float(value) for value in ordered],
    }


def match_person_matrix(
    query_matrix: np.ndarray,
    people: Dict[str, Dict[str, Any]],
) -> tuple[List[str], np.ndarray]:
    """Vectorised blended match scores for many queries against all people.

    ``people`` maps person id to ``{"centroid": vector, "prototypes": [...]}``.
    Returns ``(person_ids, scores)`` where ``scores`` has shape
    ``(queries, people)``. Orientation mismatch (legacy rows with a different
    embedding dimension) is ignored instead of crashing grouping.
    """
    person_ids = sorted(people)
    query = np.asarray(query_matrix, dtype=np.float32)
    if query.size == 0 or not person_ids:
        rows = int(query.shape[0]) if query.ndim >= 1 else 0
        return person_ids, np.zeros((rows, 0), dtype=np.float32)
    if query.ndim != 2:
        query = query.reshape(1, -1)
    finite_rows = np.all(np.isfinite(query), axis=1, keepdims=True)
    query = np.where(finite_rows, query, 0.0)
    query_norms = np.linalg.norm(query, axis=1, keepdims=True)
    query = query / np.where(query_norms > 0, query_norms, 1.0)
    scores = np.zeros((query.shape[0], len(person_ids)), dtype=np.float32)
    for column, person_id in enumerate(person_ids):
        model = people.get(person_id) or {}
        prototype_list = model.get("prototypes") or []
        if not prototype_list:
            continue
        prototype_vectors: List[np.ndarray] = []
        for item in prototype_list:
            vector = _unit(item)
            if (
                vector.shape == (query.shape[1],)
                and np.all(np.isfinite(vector))
                and np.any(vector)
            ):
                prototype_vectors.append(vector)
        if not prototype_vectors:
            continue
        matrix = np.stack(prototype_vectors).astype(np.float32)
        if matrix.shape[1] != query.shape[1]:
            continue
        similarities = np.clip(query @ matrix.T, -1.0, 1.0)
        ordered = np.sort(similarities, axis=1)[:, ::-1]
        top1 = ordered[:, 0]
        k = min(TOP_K, ordered.shape[1])
        top_k_mean = np.mean(ordered[:, :k], axis=1)
        centroid = model.get("centroid")
        if centroid is None:
            centroid_similarity = np.mean(ordered, axis=1)
        else:
            centroid_vector = _unit(centroid)
            if centroid_vector.shape[0] != query.shape[1] or not np.any(centroid_vector):
                centroid_similarity = np.mean(ordered, axis=1)
            else:
                centroid_similarity = np.clip(query @ centroid_vector, -1.0, 1.0)
        blended = (
            WEIGHT_TOP1 * top1
            + WEIGHT_TOP_K * top_k_mean
            + WEIGHT_CENTROID * centroid_similarity
        )
        scores[:, column] = np.clip(blended, 0.0, 1.0).astype(np.float32)
    return person_ids, scores
