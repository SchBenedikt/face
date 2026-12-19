"""Identity grouping for face embeddings.

The app stores one unit-normalised embedding per detected face. Grouping those
embeddings into identities is a clustering problem, not a simple threshold:
same-person and different-person score ranges depend on the active embedding
model. This module keeps clustering deterministic and exposes proposals for
review before names are assigned.

Algorithm (hybrid of centroid clustering and density-based ideas):

1. **Blocked centroid assignment.** Faces are sorted by ID and processed in
   blocks. Each block is compared to the existing cluster centroids with one
   vectorised matrix product; unmatched faces form new clusters inside the
   block. This keeps the Python overhead low and avoids loading N x N
   similarity matrices for large libraries.
2. **Bounded-memory cluster merge.** Cluster centroids that are clearly closer
   than the grouping threshold are merged with union-find. The centroid matrix
   is compared in bounded row blocks, so memory stays small; the previous
   300-cluster cap is lifted up to ``MAX_MERGE_CLUSTERS``.
3. **Density refinement (DBSCAN-style core concept, as used by Immich).**
   Clusters with at least ``core_min_size`` faces are stable "core" clusters.
   A face in a smaller cluster may move to a core cluster if it clearly
   matches it; small clusters never attract faces from other clusters. This
   stops bridge faces from chaining two people together while keeping
   single-face groups available for review.

Only numpy is used; no additional clustering dependency is required. Results
are stable across reruns because input order is fixed by face ID.
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from face_core.similarity import normalise_embedding
from face_core.config import FACE_GROUPING_MARGIN, FACE_GROUPING_THRESHOLD

DEFAULT_GROUPING_THRESHOLD = FACE_GROUPING_THRESHOLD
DEFAULT_GROUPING_MARGIN = FACE_GROUPING_MARGIN
# Two clusters are merged only when their centroids are clearly closer than the
# grouping threshold. This repairs order effects without joining look-alikes.
MERGE_MARGIN = 0.05
# Merging compares cluster centroids pairwise (blocked to bound memory). Above
# this many clusters the quadratic work is skipped; unique faces stay grouped
# as they are.
MAX_MERGE_CLUSTERS = 12000
# Faces per assignment block. Larger blocks use BLAS more efficiently but
# compare against slightly staler centroids.
ASSIGNMENT_BLOCK_SIZE = 512
# Maximum number of similarity values per centroid-merge block (~32 MiB).
MERGE_BLOCK_VALUES = 8_000_000
# A cluster with this many faces is dense enough ("core") to absorb faces from
# smaller clusters during density refinement. Set to 1 to disable.
DEFAULT_CORE_MIN_SIZE = 3

ClusterMember = Tuple[str, np.ndarray]
ConstraintPairs = Sequence[Sequence[str]]


def _pair_key(first: Any, second: Any) -> Tuple[str, str] | None:
    a, b = str(first or "").strip(), str(second or "").strip()
    if not a or not b or a == b:
        return None
    return (a, b) if a < b else (b, a)


def _normalise_constraint_pairs(pairs: ConstraintPairs | None) -> set[Tuple[str, str]]:
    normalised: set[Tuple[str, str]] = set()
    for entry in pairs or ():
        try:
            first, second = entry
        except (TypeError, ValueError):
            continue
        key = _pair_key(first, second)
        if key is not None:
            normalised.add(key)
    return normalised


def _forbidden_index(pairs: set[Tuple[str, str]]) -> Dict[str, set[str]]:
    """Map each face id to the face ids it must never share a cluster with."""
    index: Dict[str, set[str]] = {}
    for first, second in pairs:
        index.setdefault(first, set()).add(second)
        index.setdefault(second, set()).add(first)
    return index


def centroid_of(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    """Return the unit-length mean of the given embeddings."""
    matrix = np.asarray(list(embeddings), dtype=np.float32)
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    return normalise_embedding(matrix.mean(axis=0))


def _cluster_member_ids(
    members: List[List[ClusterMember]],
) -> List[set[str]]:
    return [{face_id for face_id, _ in cluster} for cluster in members]


def _cluster_forbidden_ids(
    members: List[List[ClusterMember]],
    forbidden: Dict[str, set[str]],
) -> List[set[str]]:
    result: List[set[str]] = []
    for cluster in members:
        blocked: set[str] = set()
        for face_id, _ in cluster:
            blocked.update(forbidden.get(face_id, ()))
        result.append(blocked)
    return result


def _merge_close_clusters(
    members: List[List[ClusterMember]],
    centroids: np.ndarray,
    threshold: float,
    forbidden: Dict[str, set[str]] | None = None,
) -> List[List[ClusterMember]]:
    """Merge clusters whose centroid similarity exceeds threshold + margin.

    Uses union-find and compares centroids in bounded row blocks so memory use
    does not grow with the square of the cluster count. Clusters that contain
    a user-marked different-person pair are never merged.
    """
    count = len(members)
    if count < 2 or count > MAX_MERGE_CLUSTERS:
        return members

    merge_threshold = min(0.99, threshold + MERGE_MARGIN)
    block_size = max(1, min(count, MERGE_BLOCK_VALUES // max(1, count)))
    parent = list(range(count))
    member_ids = _cluster_member_ids(members) if forbidden else None
    forbidden_ids = _cluster_forbidden_ids(members, forbidden) if forbidden else None

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> bool:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return False
        if member_ids is not None and forbidden_ids is not None:
            if (member_ids[left_root] & forbidden_ids[right_root]) or (
                member_ids[right_root] & forbidden_ids[left_root]
            ):
                return False
        if left_root < right_root:
            parent[right_root] = left_root
            new_root, old_root = left_root, right_root
        else:
            parent[left_root] = right_root
            new_root, old_root = right_root, left_root
        if member_ids is not None and forbidden_ids is not None:
            member_ids[new_root] |= member_ids[old_root]
            forbidden_ids[new_root] |= forbidden_ids[old_root]
        return True

    merged_any = False
    for start in range(0, count, block_size):
        stop = min(count, start + block_size)
        similarities = centroids[start:stop] @ centroids.T
        rows, cols = np.nonzero(similarities >= merge_threshold)
        for row_offset, column in zip(rows.tolist(), cols.tolist()):
            left = start + row_offset
            if left < column:
                if union(left, column):
                    merged_any = True
    if not merged_any:
        return members

    roots: Dict[int, List[int]] = {}
    for index in range(count):
        roots.setdefault(find(index), []).append(index)
    if len(roots) == count:
        return members

    return [
        [member for index in indices for member in members[index]]
        for indices in roots.values()
    ]


def _choose_allowed_existing_cluster(
    similarities: np.ndarray,
    members: List[List[ClusterMember]],
    blocked: set[str],
    threshold: float,
    margin: float,
) -> Tuple[int | None, float]:
    """Pick the best existing cluster that contains no forbidden face."""
    allowed: List[Tuple[int, float]] = []
    for index in np.argsort(-similarities).tolist():
        similarity = float(similarities[index])
        if similarity < threshold:
            break
        if any(member_id in blocked for member_id, _ in members[index]):
            continue
        allowed.append((index, similarity))
        if len(allowed) == 2:
            break
    if not allowed:
        return None, 0.0
    best_index, best_similarity = allowed[0]
    second_similarity = allowed[1][1] if len(allowed) > 1 else -1.0
    if second_similarity >= 0.0 and (best_similarity - second_similarity) < margin:
        return None, 0.0
    return best_index, best_similarity


def _choose_allowed_local_cluster(
    similarities: np.ndarray,
    local_members: List[List[int]],
    unmatched: List[int],
    block_ids: Sequence[str],
    blocked: set[str],
    threshold: float,
    margin: float,
) -> Tuple[int | None, float]:
    """Pick the best local cluster that contains no forbidden face."""
    allowed: List[Tuple[int, float]] = []
    for index in np.argsort(-similarities).tolist():
        similarity = float(similarities[index])
        if similarity < threshold:
            break
        if any(
            block_ids[unmatched[local_index]] in blocked
            for local_index in local_members[index]
        ):
            continue
        allowed.append((index, similarity))
        if len(allowed) == 2:
            break
    if not allowed:
        return None, 0.0
    best_index, best_similarity = allowed[0]
    second_similarity = allowed[1][1] if len(allowed) > 1 else -1.0
    if second_similarity >= 0.0 and (best_similarity - second_similarity) < margin:
        return None, 0.0
    return best_index, best_similarity


def _assign_block(
    block_ids: Sequence[str],
    block_vectors: np.ndarray,
    members: List[List[ClusterMember]],
    centroid_matrix: np.ndarray,
    sums: np.ndarray,
    centroid_count: int,
    threshold: float,
    margin: float,
    forbidden: Dict[str, set[str]] | None = None,
) -> int:
    """Assign one block of faces and update cluster centroids in place."""
    if centroid_count:
        existing_sims = block_vectors @ centroid_matrix[:centroid_count].T
    else:
        existing_sims = np.empty((len(block_ids), 0), dtype=np.float32)

    unmatched: List[int] = []
    touched: set[int] = set()
    for row_index, face_id in enumerate(block_ids):
        blocked = forbidden.get(face_id) if forbidden else None
        if centroid_count:
            similarities = existing_sims[row_index]
            if blocked:
                best_index, best_similarity = _choose_allowed_existing_cluster(
                    similarities, members, blocked, threshold, margin
                )
                if best_index is not None:
                    vector = block_vectors[row_index]
                    members[best_index].append((face_id, vector))
                    sums[best_index] += vector
                    touched.add(best_index)
                    continue
                unmatched.append(row_index)
                continue
            if centroid_count == 1:
                best_index = 0
                best_similarity = float(similarities[0])
                second_similarity = -1.0
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
            unambiguous = (
                second_similarity < 0.0
                or (best_similarity - second_similarity) >= margin
            )
            if best_similarity >= threshold and unambiguous:
                vector = block_vectors[row_index]
                members[best_index].append((face_id, vector))
                sums[best_index] += vector
                touched.add(best_index)
                continue
        unmatched.append(row_index)

    # Recompute touched centroids once per block instead of once per face.
    for index in touched:
        centroid_matrix[index] = normalise_embedding(sums[index])

    if not unmatched:
        return centroid_count

    # Unmatched faces cluster among themselves inside this block.
    unmatched_vectors = block_vectors[unmatched]
    unmatched_norms = np.linalg.norm(unmatched_vectors, axis=1, keepdims=True)
    unmatched_units = unmatched_vectors / np.where(unmatched_norms > 0, unmatched_norms, 1.0)
    local_count = 0
    local_sums = np.zeros((len(unmatched), unmatched_units.shape[1]), dtype=np.float32)
    local_centroids = np.zeros((len(unmatched), unmatched_units.shape[1]), dtype=np.float32)
    local_members: List[List[int]] = []

    for local_index, row_index in enumerate(unmatched):
        vector = unmatched_units[local_index]
        face_id = block_ids[row_index]
        if local_count:
            similarities = local_centroids[:local_count] @ vector
            blocked = forbidden.get(face_id) if forbidden else None
            if blocked:
                best_index, best_similarity = _choose_allowed_local_cluster(
                    similarities, local_members, unmatched, block_ids,
                    blocked, threshold, margin,
                )
                if best_index is not None:
                    local_members[best_index].append(local_index)
                    local_sums[best_index] += vector
                    local_centroids[best_index] = normalise_embedding(
                        local_sums[best_index]
                    )
                    continue
                local_members.append([local_index])
                local_sums[local_count] = vector
                local_centroids[local_count] = vector
                local_count += 1
                continue
            if local_count == 1:
                best_index = 0
                best_similarity = float(similarities[0])
                second_similarity = -1.0
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
            unambiguous = (
                second_similarity < 0.0
                or (best_similarity - second_similarity) >= margin
            )
            if best_similarity >= threshold and unambiguous:
                local_members[best_index].append(local_index)
                local_sums[best_index] += vector
                local_centroids[best_index] = normalise_embedding(local_sums[best_index])
                continue
        local_members.append([local_index])
        local_sums[local_count] = vector
        local_centroids[local_count] = vector
        local_count += 1

    for local_indices in local_members:
        new_members = [
            (block_ids[unmatched[local_index]], unmatched_vectors[local_index])
            for local_index in local_indices
        ]
        members.append(new_members)
        vector_sum = np.sum(
            [vector for _, vector in new_members], axis=0, dtype=np.float32
        )
        sums[centroid_count] = vector_sum
        centroid_matrix[centroid_count] = normalise_embedding(vector_sum)
        centroid_count += 1
    return centroid_count


def _refine_small_clusters(
    members: List[List[ClusterMember]],
    core_min_size: int,
    threshold: float,
    margin: float,
    forbidden: Dict[str, set[str]] | None = None,
) -> List[List[ClusterMember]]:
    """Move faces of small clusters into clearly matching core clusters.

    This mirrors the DBSCAN core-point idea without hiding small groups: faces
    that fit no core cluster stay in their own reviewable group of one (or a
    small group), but dense clusters cannot chain across bridge faces. Faces
    marked as different people never move into a conflicting core cluster.
    """
    if core_min_size <= 1 or len(members) < 2:
        return members

    core_indices = [index for index, cluster in enumerate(members) if len(cluster) >= core_min_size]
    small_indices = [index for index, cluster in enumerate(members) if len(cluster) < core_min_size]
    if not core_indices or not small_indices:
        return members

    core_centroids = np.stack(
        [centroid_of([vector for _, vector in members[index]]) for index in core_indices]
    ).astype(np.float32)
    core_member_ids = (
        [{face_id for face_id, _ in members[index]} for index in core_indices]
        if forbidden
        else None
    )

    changed = False
    for small_index in small_indices:
        remaining: List[ClusterMember] = []
        for face_id, vector in members[small_index]:
            similarities = core_centroids @ vector
            blocked = forbidden.get(face_id) if forbidden else None
            if blocked and core_member_ids is not None:
                allowed: List[Tuple[int, float]] = []
                for position in np.argsort(-similarities).tolist():
                    similarity = float(similarities[position])
                    if similarity < threshold:
                        break
                    if core_member_ids[position] & blocked:
                        continue
                    allowed.append((position, similarity))
                    if len(allowed) == 2:
                        break
                if not allowed:
                    remaining.append((face_id, vector))
                    continue
                first_position, first_similarity = allowed[0]
                second_similarity = (
                    allowed[1][1] if len(allowed) > 1 else -1.0
                )
                if second_similarity >= 0.0 and (
                    first_similarity - second_similarity
                ) < margin:
                    remaining.append((face_id, vector))
                    continue
                best_index, best_similarity = first_position, first_similarity
            elif len(core_indices) == 1:
                best_index = 0
                best_similarity = float(similarities[0])
                second_similarity = -1.0
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
            unambiguous = (
                second_similarity < 0.0
                or (best_similarity - second_similarity) >= margin
            )
            if best_similarity >= threshold and unambiguous:
                members[core_indices[best_index]].append((face_id, vector))
                if core_member_ids is not None:
                    core_member_ids[best_index].add(face_id)
                changed = True
            else:
                remaining.append((face_id, vector))
        members[small_index] = remaining

    if not changed:
        return members
    return [cluster for cluster in members if cluster]


def _apply_must_link(
    members: List[List[ClusterMember]],
    must_pairs: set[Tuple[str, str]],
    forbidden: Dict[str, set[str]] | None = None,
) -> List[List[ClusterMember]]:
    """Merge clusters that contain a user-confirmed same-person pair.

    Contradictions with different-person feedback are resolved in favour of
    the different-person constraint: the conflicting merge is skipped.
    """
    if not members or not must_pairs:
        return members
    cluster_of: Dict[str, int] = {}
    for index, cluster in enumerate(members):
        for face_id, _ in cluster:
            cluster_of[face_id] = index

    count = len(members)
    parent = list(range(count))
    member_ids = _cluster_member_ids(members) if forbidden else None
    forbidden_ids = _cluster_forbidden_ids(members, forbidden) if forbidden else None

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for first, second in must_pairs:
        left, right = cluster_of.get(first), cluster_of.get(second)
        if left is None or right is None:
            continue
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            continue
        if member_ids is not None and forbidden_ids is not None:
            if (member_ids[left_root] & forbidden_ids[right_root]) or (
                member_ids[right_root] & forbidden_ids[left_root]
            ):
                continue
        if left_root < right_root:
            parent[right_root] = left_root
            new_root, old_root = left_root, right_root
        else:
            parent[left_root] = right_root
            new_root, old_root = right_root, left_root
        if member_ids is not None and forbidden_ids is not None:
            member_ids[new_root] |= member_ids[old_root]
            forbidden_ids[new_root] |= forbidden_ids[old_root]

    grouped: Dict[int, List[ClusterMember]] = {}
    for index, cluster in enumerate(members):
        grouped.setdefault(find(index), []).extend(cluster)
    return list(grouped.values())


def group_embeddings(
    face_ids: Sequence[str],
    embeddings: Sequence[np.ndarray],
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
    must_link: ConstraintPairs | None = None,
    cannot_link: ConstraintPairs | None = None,
) -> List[Dict[str, Any]]:
    """Group unit-length embeddings into identity clusters.

    A face joins an existing cluster only if its similarity to that centroid
    reaches ``threshold`` *and* beats the second-best cluster by ``margin``.
    The margin prevents a face that looks similar to two different people from
    silently joining one of them. Faces that fit nowhere become a new cluster.
    Faces in clusters smaller than ``core_min_size`` may move to a clearly
    matching core cluster; small clusters never chain into each other.

    ``must_link`` pairs (user-confirmed same person) keep their faces in one
    cluster even below the threshold. ``cannot_link`` pairs (user-confirmed
    different people) are never grouped together even above the threshold.
    When both constraints contradict each other, ``cannot_link`` wins.

    The deterministic order (face id), bounded-memory merge and fixed block
    size keep the result stable across reruns. Returned clusters include
    singletons; callers decide which minimum size they want to display.
    """
    if len(face_ids) != len(embeddings):
        raise ValueError("face_ids and embeddings must have the same length")

    items: List[ClusterMember] = []
    for face_id, embedding in zip(face_ids, embeddings):
        vector = normalise_embedding(embedding)
        if not np.any(vector):
            continue
        items.append((str(face_id), vector))
    items.sort(key=lambda item: item[0])
    if not items:
        return []

    known_ids = {face_id for face_id, _ in items}
    must_pairs = {
        pair for pair in _normalise_constraint_pairs(must_link)
        if pair[0] in known_ids and pair[1] in known_ids
    }
    cannot_pairs = {
        pair for pair in _normalise_constraint_pairs(cannot_link)
        if pair[0] in known_ids and pair[1] in known_ids
    }
    must_pairs -= cannot_pairs
    forbidden = _forbidden_index(cannot_pairs) if cannot_pairs else None

    dimension = items[0][1].shape[0]
    face_count = len(items)
    centroid_matrix = np.zeros((face_count, dimension), dtype=np.float32)
    sums = np.zeros((face_count, dimension), dtype=np.float32)
    members: List[List[ClusterMember]] = []
    centroid_count = 0

    block_size = max(1, ASSIGNMENT_BLOCK_SIZE)
    for start in range(0, face_count, block_size):
        stop = min(face_count, start + block_size)
        block_items = items[start:stop]
        block_ids = [face_id for face_id, _ in block_items]
        block_vectors = np.stack([vector for _, vector in block_items]).astype(np.float32)
        centroid_count = _assign_block(
            block_ids,
            block_vectors,
            members,
            centroid_matrix,
            sums,
            centroid_count,
            threshold,
            margin,
            forbidden,
        )

    members = _merge_close_clusters(
        members, centroid_matrix[:centroid_count].copy(), threshold, forbidden
    )
    members = _refine_small_clusters(
        members, core_min_size, threshold, margin, forbidden
    )
    members = _apply_must_link(members, must_pairs, forbidden)

    groups = []
    for cluster_members in members:
        centroid = centroid_of([vector for _, vector in cluster_members])
        similarities = [
            float(np.dot(vector, centroid)) for _, vector in cluster_members
        ]
        groups.append({
            "face_ids": [face_id for face_id, _ in cluster_members],
            "centroid": centroid,
            "mean_similarity": float(np.mean(similarities)) if similarities else 0.0,
            "min_similarity": float(np.min(similarities)) if similarities else 0.0,
        })

    groups.sort(
        key=lambda group: (
            -len(group["face_ids"]),
            -group["mean_similarity"],
            group["face_ids"][0],
        )
    )
    return groups


# --- Review proposals -------------------------------------------------------
# Clustering keeps uncertain cases apart. These helpers surface near-threshold
# pairs and weak members as explicit review proposals; they never change names
# or clusters on their own.
MAX_MERGE_PROPOSALS = 25
MAX_SPLIT_PROPOSALS = 25
MERGE_PROPOSAL_LOWER_MARGIN = 0.08
SPLIT_OUTLIER_MARGIN = 0.10


def propose_cluster_merges(
    clusters: Sequence[Dict[str, Any]],
    threshold: float,
    forbidden_pairs: ConstraintPairs | None = None,
    max_proposals: int = MAX_MERGE_PROPOSALS,
) -> List[Dict[str, Any]]:
    """Return near-threshold cluster pairs worth a manual review.

    A pair is proposed when its centroid similarity lies just below the merge
    threshold (at least ``threshold - 0.08``). Pairs containing a user-marked
    different-person constraint are skipped. Proposals are sorted by
    similarity and never merge anything by themselves.
    """
    count = len(clusters)
    if count < 2 or max_proposals <= 0:
        return []
    forbidden = _forbidden_index(_normalise_constraint_pairs(forbidden_pairs))
    centroids: List[np.ndarray] = []
    for cluster in clusters:
        vector = normalise_embedding(cluster.get("centroid", []))
        if not np.any(vector):
            return []
        centroids.append(vector)
    if len({vector.shape[0] for vector in centroids}) != 1:
        return []
    lower = max(0.0, float(threshold) - MERGE_PROPOSAL_LOWER_MARGIN)
    upper = min(0.999, float(threshold) + MERGE_MARGIN)
    matrix = np.stack(centroids).astype(np.float32)
    member_ids = [set(str(face_id) for face_id in cluster.get("face_ids", [])) for cluster in clusters]
    blocked = [set() for _ in range(count)]
    if forbidden:
        for index, ids in enumerate(member_ids):
            blocked[index] = set().union(*(forbidden.get(face_id, set()) for face_id in ids)) if ids else set()

    proposals: List[Dict[str, Any]] = []
    for left in range(count - 1):
        similarities = matrix[left] @ matrix[left + 1:].T
        candidates = np.where((similarities >= lower) & (similarities < upper))[0]
        for offset in candidates.tolist():
            right = left + 1 + offset
            if forbidden and ((member_ids[left] & blocked[right]) or (member_ids[right] & blocked[left])):
                continue
            proposals.append({
                "left_index": left,
                "right_index": right,
                "left_face_ids": list(clusters[left].get("face_ids", [])),
                "right_face_ids": list(clusters[right].get("face_ids", [])),
                "similarity": float(similarities[offset]),
                "reason": "centroids are close but below the merge threshold",
            })
    proposals.sort(key=lambda item: (-item["similarity"], item["left_index"], item["right_index"]))
    return proposals[:max_proposals]


def propose_cluster_splits(
    groups: Sequence[Dict[str, Any]],
    threshold: float,
    max_proposals: int = MAX_SPLIT_PROPOSALS,
) -> List[Dict[str, Any]]:
    """Return weak members of multi-face groups that may be a different person.

    The weakest face of each group size >= 2 is proposed only when its
    similarity to the group center is clearly below the grouping threshold
    (``threshold - 0.10``). One proposal per group is returned so the review
    list stays focused.
    """
    proposals: List[Dict[str, Any]] = []
    cutoff = max(0.0, float(threshold) - SPLIT_OUTLIER_MARGIN)
    for group_index, group in enumerate(groups):
        faces = group.get("faces") or []
        if len(faces) < 2:
            continue
        weakest = min(
            faces,
            key=lambda face: float(face.get("group_similarity", 0.0)),
        )
        similarity = float(weakest.get("group_similarity", 0.0))
        if similarity >= cutoff:
            continue
        proposals.append({
            "group_index": group_index,
            "face_id": str(weakest.get("face_id", "")),
            "other_face_ids": [
                str(face.get("face_id", ""))
                for face in faces
                if face.get("face_id") != weakest.get("face_id")
            ],
            "similarity": similarity,
            "mean_similarity": float(group.get("mean_similarity", 0.0)),
            "reason": "weakest face is clearly below the grouping threshold",
        })
    proposals.sort(key=lambda item: (item["similarity"], item["group_index"]))
    return proposals[:max_proposals]
