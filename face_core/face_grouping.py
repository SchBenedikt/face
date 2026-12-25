"""Identity grouping for face embeddings.

The app stores one unit-normalised embedding per detected face. Grouping those
embeddings into identities is a clustering problem, not a simple threshold:
same-person and different-person score ranges depend on the active embedding
model. This module keeps clustering deterministic and exposes proposals for
review before names are assigned.

Algorithm (mutual k-nearest-neighbour graph, inspired by Immich's use of a
cosine distance limit and DBSCAN-style core points instead of single-linkage
centroid chaining):

1. **Two-tier mutual kNN graph.** Every face is compared with all other faces
   in bounded row blocks (exact cosine top-k, no N x N matrix retained). An
   edge exists only when both faces rank each other among their top
   ``k_neighbors`` and their cosine similarity reaches the weak threshold
   (``threshold - weak_margin`` by default). Strong mutual edges (>= the core
   threshold ``threshold``) form dense identity cores. Weak mutual edges only
   attach a singleton to exactly one core, or pair two singletons pointing
   exclusively at each other; they never merge two multi-face cores. Like
   Immich's ``minFaces`` core-point rule, only cores with at least
   ``core_min_size`` faces absorb weak attachments. A single borderline face
   therefore cannot chain unrelated identities, even in small libraries.
2. **Connected components.** Components formed by strong edges plus validated
   weak attachments become identity clusters. A final articulation check
   detaches single faces that bridge two otherwise unrelated components (the
   remaining parts have clearly different centroids). Isolated faces stay
   singletons for manual review; small valid pairs (2 photos) are kept instead
   of being dropped by a growing minimum cluster size.
3. **Precision guard.** Large clusters with low mean pairwise similarity are
   regrouped at the stricter 0.72 cosine threshold, and very weak two-face
   pairs stay singletons for manual review. User-confirmed ``must_link``
   clusters are never split.
4. **Constraints.** User-confirmed ``must_link`` pairs merge components,
   ``cannot_link`` pairs are checked before every union so they stay apart even
   transitively.

Only numpy is used; no additional clustering dependency is required. Results
are stable across reruns because input order is fixed by face ID. The legacy
centroid helpers (``_merge_close_clusters``, ``_split_incoherent_clusters``,
``_refine_small_clusters``) remain available for benchmarks and tests but are
not part of the default grouping path anymore.

For incremental Nextcloud grouping, ``assign_new_faces_incremental`` compares
new detections against existing cluster candidates (multi-member vote) and
groups remaining new/ungrouped faces with the same mutual-kNN graph, so
cluster IDs and titles are preserved instead of being deleted and recreated.
"""
from __future__ import annotations

import heapq
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np

from face_core.similarity import normalise_embedding
from face_core.config import (
    FACE_GROUPING_MARGIN,
    FACE_GROUPING_THRESHOLD,
    FACE_GROUPING_WEAK_MARGIN,
)

DEFAULT_GROUPING_THRESHOLD = FACE_GROUPING_THRESHOLD
DEFAULT_GROUPING_MARGIN = FACE_GROUPING_MARGIN
DEFAULT_WEAK_MARGIN = FACE_GROUPING_WEAK_MARGIN
# Mutual kNN graph parameters. Top-20 neighbours give identity clusters enough
# connectivity while bounding the degree of every face.
DEFAULT_NEIGHBOR_COUNT = 20
# Neighbour search backends: exact blocked BLAS search for small/medium sets;
# IVF-Flat for large sets; auto switches to IVF at this many valid faces.
DEFAULT_NEIGHBOR_BACKEND = "auto"
VALID_NEIGHBOR_BACKENDS = ("exact", "ivf", "auto")
AUTO_IVF_MIN_FACES = 50_000
# Maximum similarity values per neighbour-search block (~32 MiB float32).
NEIGHBOR_BLOCK_VALUES = 8_000_000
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
# A small cluster may join a core slightly below the strong threshold because
# the averaged core centroid is more reliable than one face; the ambiguity
# margin still applies. Confident singleton pairs may be recovered just below
# the weak threshold when they are mutual best matches with a clear margin.
DEFAULT_ATTACH_TOLERANCE = 0.015
DEFAULT_PAIR_RECOVERY_DROP = 0.02
DEFAULT_PAIR_RECOVERY_MARGIN = 0.04
# Core clusters have reliable centroids, so they may absorb faces from small
# clusters down to threshold - tolerance. The ambiguity margin still applies.
REFINE_TOLERANCE = 0.04
REFINE_MAX_ROUNDS = 2
# Suspicious-cluster split: a deterministic 2-means split must improve the mean
# within-cluster pairwise similarity by this much (cosine units) before the
# cluster is split. Tested against compact same-person clusters, which improve
# by about 0.03-0.05, while lookalike mixes improve by about 0.08-0.11.
SPLIT_COHESION_GAIN = 0.065
SPLIT_MIN_CLUSTER_SIZE = 4
SPLIT_MIN_SIDE_SIZE = 2
SPLIT_MAX_DEPTH = 2
SPLIT_MAX_CLUSTER_SIZE = 2000
SPLIT_MAX_ITERATIONS = 25
# Precision-first cohesion guard: large, low-cohesion clusters may combine
# several lookalike identities (for example siblings). Their members are
# regrouped at a stricter identity threshold, and very weak two-face pairs
# are left ungrouped for manual review instead of being shown as a person.
PRECISION_GUARD_MIN_CLUSTER_SIZE = 15
PRECISION_GUARD_COHESION_THRESHOLD = 0.55
PRECISION_GUARD_REGROUP_THRESHOLD = 0.72
PRECISION_GUARD_WEAK_PAIR_SIMILARITY = 0.50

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


def _spherical_two_means(vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray] | None:
    """Deterministic 2-means on unit vectors seeded by a farthest pair."""
    count = len(vectors)
    if count < 2:
        return None
    opposite = int(np.argmin(vectors @ vectors[0]))
    if opposite == 0:
        return None
    first = int(np.argmin(vectors @ vectors[opposite]))
    second = int(np.argmin(vectors @ vectors[first]))
    if first == second:
        return None
    centers = np.stack([vectors[first], vectors[second]]).astype(np.float32)
    labels: np.ndarray | None = None
    for _ in range(SPLIT_MAX_ITERATIONS):
        similarities = vectors @ centers.T
        new_labels = np.argmax(similarities, axis=1)
        if labels is not None and np.array_equal(new_labels, labels):
            break
        labels = new_labels
        first_mask = labels == 0
        first_count = int(np.sum(first_mask))
        if first_count == 0 or first_count == count:
            return None
        first_sum = vectors[first_mask].sum(axis=0)
        second_sum = vectors[~first_mask].sum(axis=0)
        first_norm = float(np.linalg.norm(first_sum))
        second_norm = float(np.linalg.norm(second_sum))
        if first_norm <= 1e-10 or second_norm <= 1e-10:
            return None
        centers[0] = first_sum / first_norm
        centers[1] = second_sum / second_norm
    if labels is None:
        return None
    return labels, centers


def _split_incoherent_clusters(
    members: List[List[ClusterMember]],
    *,
    gain_threshold: float = SPLIT_COHESION_GAIN,
    min_cluster_size: int = SPLIT_MIN_CLUSTER_SIZE,
    min_side: int = SPLIT_MIN_SIDE_SIZE,
    max_depth: int = SPLIT_MAX_DEPTH,
    max_cluster_size: int = SPLIT_MAX_CLUSTER_SIZE,
    must_pairs: set[Tuple[str, str]] | None = None,
) -> List[List[ClusterMember]]:
    """Split clusters that are chains of two different identities.

    Greedy centroid assignment and centroid merges can combine two lookalike
    identities when the grouping threshold is low enough. Such a mixed cluster
    is split by deterministic 2-means when the split clearly raises the mean
    within-cluster pairwise similarity. Compact same-person clusters improve
    far less and stay intact. Clusters containing a user-confirmed must-link
    pair are never split.
    """
    if not members or gain_threshold <= 0.0 or max_depth <= 0:
        return members
    must_neighbours: Dict[str, set[str]] = {}
    for first, second in must_pairs or ():
        must_neighbours.setdefault(first, set()).add(second)
        must_neighbours.setdefault(second, set()).add(first)

    def process(cluster: List[ClusterMember], depth: int) -> List[List[ClusterMember]]:
        count = len(cluster)
        if (
            depth >= max_depth
            or count < min_cluster_size
            or count > max_cluster_size
        ):
            return [cluster]
        if must_neighbours:
            cluster_ids = {face_id for face_id, _ in cluster}
            if any(
                neighbour in cluster_ids
                for face_id in cluster_ids
                for neighbour in must_neighbours.get(face_id, ())
            ):
                return [cluster]
        vectors = np.stack([vector for _, vector in cluster]).astype(np.float32)
        total = vectors.sum(axis=0)
        all_pairs = count * (count - 1)
        whole_cohesion = (float(np.dot(total, total)) - count) / all_pairs
        result = _spherical_two_means(vectors)
        if result is None:
            return [cluster]
        labels, _centers = result
        first_mask = labels == 0
        first_count = int(np.sum(first_mask))
        second_count = count - first_count
        if first_count < min_side or second_count < min_side:
            return [cluster]
        first_sum = vectors[first_mask].sum(axis=0)
        second_sum = vectors[~first_mask].sum(axis=0)
        first_pairs = first_count * (first_count - 1)
        second_pairs = second_count * (second_count - 1)
        first_cohesion = (float(np.dot(first_sum, first_sum)) - first_count) / first_pairs
        second_cohesion = (float(np.dot(second_sum, second_sum)) - second_count) / second_pairs
        within_cohesion = (
            first_cohesion * first_pairs + second_cohesion * second_pairs
        ) / (first_pairs + second_pairs)
        if within_cohesion - whole_cohesion < gain_threshold:
            return [cluster]
        first_cluster = [cluster[index] for index in np.where(first_mask)[0]]
        second_cluster = [cluster[index] for index in np.where(~first_mask)[0]]
        return process(first_cluster, depth + 1) + process(second_cluster, depth + 1)

    result: List[List[ClusterMember]] = []
    for cluster in members:
        result.extend(process(cluster, 0))
    return result


def _refine_small_clusters(
    members: List[List[ClusterMember]],
    core_min_size: int,
    threshold: float,
    margin: float,
    forbidden: Dict[str, set[str]] | None = None,
    *,
    tolerance: float = 0.0,
    rounds: int = 1,
    locked_face_ids: set[str] | None = None,
    max_source_size: int | None = None,
    max_affinity: Mapping[str, float] | None = None,
) -> List[List[ClusterMember]]:
    """Move faces of small clusters into clearly matching core clusters.

    This mirrors the DBSCAN core-point idea without hiding small groups: faces
    that fit no core cluster stay in their own reviewable group of one (or a
    small group), but dense clusters cannot chain across bridge faces. Core
    clusters may absorb down to ``threshold - tolerance`` because their
    averaged centroid is more reliable than a single face; the ambiguity
    margin still applies. Faces marked as different people never move into a
    conflicting core cluster. Clusters containing a user-confirmed must-link
    face in ``locked_face_ids`` are never split or moved. When ``max_affinity``
    is supplied, a core centroid must also beat the face's strongest
    single-face neighbour by the ambiguity margin; a singleton with a closer
    lookalike match elsewhere is therefore not absorbed by a wrong core.
    """
    if core_min_size <= 1 or len(members) < 2:
        return members
    attach_threshold = float(threshold) - max(0.0, float(tolerance))
    locked = locked_face_ids or set()
    current = members
    for _ in range(max(1, int(rounds))):
        core_indices = [
            index for index, cluster in enumerate(current)
            if len(cluster) >= core_min_size
        ]
        small_indices = [
            index for index, cluster in enumerate(current)
            if len(cluster) < core_min_size
            and (max_source_size is None or len(cluster) <= max_source_size)
        ]
        if not core_indices or not small_indices:
            break

        core_centroids = np.stack(
            [centroid_of([vector for _, vector in current[index]]) for index in core_indices]
        ).astype(np.float32)
        core_member_ids = (
            [{face_id for face_id, _ in current[index]} for index in core_indices]
            if forbidden
            else None
        )

        changed = False
        for small_index in small_indices:
            if locked and any(face_id in locked for face_id, _ in current[small_index]):
                continue
            remaining: List[ClusterMember] = []
            for face_id, vector in current[small_index]:
                similarities = core_centroids @ vector
                blocked = forbidden.get(face_id) if forbidden else None
                if blocked and core_member_ids is not None:
                    allowed: List[Tuple[int, float]] = []
                    for position in np.argsort(-similarities).tolist():
                        similarity = float(similarities[position])
                        if similarity < attach_threshold:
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
                neighbor_similarity = (
                    max_affinity.get(face_id) if max_affinity is not None else None
                )
                support_ok = (
                    neighbor_similarity is None
                    or best_similarity
                    >= float(neighbor_similarity) + max(0.0, float(margin))
                )
                if best_similarity >= attach_threshold and unambiguous and support_ok:
                    current[core_indices[best_index]].append((face_id, vector))
                    if core_member_ids is not None:
                        core_member_ids[best_index].add(face_id)
                    changed = True
                else:
                    remaining.append((face_id, vector))
            current[small_index] = remaining

        if not changed:
            break
        current = [cluster for cluster in current if cluster]
    return current


def _recover_confident_singletons(
    members: List[List[ClusterMember]],
    weak_threshold: float,
    forbidden: Dict[str, set[str]] | None = None,
    *,
    pair_drop: float = DEFAULT_PAIR_RECOVERY_DROP,
    recovery_margin: float = DEFAULT_PAIR_RECOVERY_MARGIN,
    locked_face_ids: set[str] | None = None,
) -> Tuple[List[List[ClusterMember]], int]:
    """Recover exclusive mutual-best singleton pairs just below the weak floor.

    Lowering the graph threshold globally would merge lookalike identities.
    Instead this narrow recovery only considers mutual best singletons that
    both clear ``weak_threshold - pair_drop`` with a clear margin over their
    next-best singleton. Faces with user constraints are never paired.
    """
    if len(members) < 2 or recovery_margin < 0.0:
        return members, 0
    locked = locked_face_ids or set()
    singletons = [
        index for index, cluster in enumerate(members)
        if len(cluster) == 1 and cluster[0][0] not in locked
    ]
    if len(singletons) < 2:
        return members, 0
    pair_threshold = max(0.0, float(weak_threshold) - max(0.0, float(pair_drop)))
    count = len(singletons)
    vectors = np.stack([members[index][0][1] for index in singletons]).astype(
        np.float32, copy=False
    )
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -2.0)
    best: List[int] = []
    best_margin: List[float] = []
    for row in range(count):
        order = np.argsort(-similarities[row])
        first = int(order[0])
        second_similarity = float(similarities[row, int(order[1])]) if count > 2 else -2.0
        best.append(first)
        best_margin.append(float(similarities[row, first]) - second_similarity)
    used: set[int] = set()
    pairs: List[List[ClusterMember]] = []
    for position in range(count):
        if position in used:
            continue
        other = best[position]
        if other == position or other in used or best[other] != position:
            continue
        similarity = float(similarities[position, other])
        if similarity < pair_threshold:
            continue
        if best_margin[position] < recovery_margin or best_margin[other] < recovery_margin:
            continue
        first_id = members[singletons[position]][0][0]
        second_id = members[singletons[other]][0][0]
        if forbidden and (
            second_id in forbidden.get(first_id, ())
            or first_id in forbidden.get(second_id, ())
        ):
            continue
        pair = sorted(
            [(first_id, members[singletons[position]][0][1]),
             (second_id, members[singletons[other]][0][1])],
            key=lambda item: item[0],
        )
        pairs.append(pair)
        used.add(position)
        used.add(other)
    if not pairs:
        return members, 0
    used_member_indices = {singletons[position] for position in used}
    result = [
        cluster for index, cluster in enumerate(members)
        if index not in used_member_indices
    ]
    result.extend(pairs)
    return result, len(pairs)


def _refine_staged_clusters(
    members: List[List[ClusterMember]],
    *,
    threshold: float,
    margin: float,
    core_min_size: int,
    weak_threshold: float,
    forbidden: Dict[str, set[str]] | None = None,
    must_pairs: set[Tuple[str, str]] | None = None,
    attach_tolerance: float = DEFAULT_ATTACH_TOLERANCE,
    pair_drop: float = DEFAULT_PAIR_RECOVERY_DROP,
    recovery_margin: float | None = None,
    max_affinity: Mapping[str, float] | None = None,
) -> Tuple[List[List[ClusterMember]], Dict[str, Any]]:
    """Apply bounded core attachment and optional singleton-pair recovery.

    Confident singleton pairs just below the weak floor are opt-in: unlike
    attach-only refinement they can split a noisy identity label into a new
    2-photo cluster, so they are returned as explicit review evidence unless
    a caller enables ``recovery_margin``.
    """
    locked = {face_id for pair in sorted(must_pairs or ()) for face_id in pair}
    before_clusters = len(members)
    refined = _refine_small_clusters(
        [list(cluster) for cluster in members],
        core_min_size=core_min_size,
        threshold=threshold,
        margin=margin,
        forbidden=forbidden,
        tolerance=attach_tolerance,
        locked_face_ids=locked,
        # Only one-face clusters may be absorbed; splitting an existing
        # 2-photo identity to attach one member risks lookalike contamination.
        max_source_size=1,
        max_affinity=max_affinity,
    )
    recovered_pairs = 0
    if recovery_margin is not None and recovery_margin >= 0.0:
        refined, recovered_pairs = _recover_confident_singletons(
            refined,
            weak_threshold=weak_threshold,
            forbidden=forbidden,
            pair_drop=pair_drop,
            recovery_margin=recovery_margin,
            locked_face_ids=locked,
        )
    return refined, {
        "clusters_before": before_clusters,
        "clusters_after": len(refined),
        "recovered_singleton_pairs": int(recovered_pairs),
        "attach_tolerance": float(attach_tolerance),
        "pair_recovery_enabled": recovery_margin is not None,
        "pair_recovery_threshold": round(
            max(0.0, float(weak_threshold) - max(0.0, float(pair_drop))), 6
        ) if recovery_margin is not None else None,
        "pair_recovery_margin": (
            float(recovery_margin) if recovery_margin is not None else None
        ),
    }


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

    for first, second in sorted(must_pairs):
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


def _top_k_neighbors(
    matrix: np.ndarray, k_neighbors: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return exact top-``k`` cosine neighbours for every row of a unit matrix.

    Similarity blocks are bounded by ``NEIGHBOR_BLOCK_VALUES`` so memory does
    not grow with N^2. Only the N x k result arrays are retained.
    """
    count = int(matrix.shape[0])
    if count <= 1:
        width = 0 if count <= 1 else max(1, min(int(k_neighbors), count - 1))
        return (
            np.zeros((count, width), dtype=np.int32),
            np.zeros((count, width), dtype=np.float32),
        )
    k_eff = max(1, min(int(k_neighbors), count - 1))
    indices = np.empty((count, k_eff), dtype=np.int32)
    similarities = np.empty((count, k_eff), dtype=np.float32)
    block_rows = max(1, min(count, NEIGHBOR_BLOCK_VALUES // max(1, count)))
    for start in range(0, count, block_rows):
        stop = min(count, start + block_rows)
        block = matrix[start:stop] @ matrix.T
        rows = np.arange(stop - start)
        block[rows, start + rows] = -2.0
        if k_eff >= count - 1:
            order = np.argsort(-block, axis=1)[:, :k_eff]
            indices[start:stop] = order.astype(np.int32)
            similarities[start:stop] = np.take_along_axis(block, order, axis=1)
            continue
        part = np.argpartition(block, -k_eff, axis=1)[:, -k_eff:]
        values = np.take_along_axis(block, part, axis=1)
        order = np.argsort(-values, axis=1)
        indices[start:stop] = np.take_along_axis(part, order, axis=1).astype(np.int32)
        similarities[start:stop] = np.take_along_axis(values, order, axis=1)
    return indices, similarities


def _mutual_graph_components(
    vectors: np.ndarray,
    k_neighbors: int,
    threshold: float,
    forbidden_by_index: Dict[int, set[int]] | None = None,
    strong_margin: float | None = None,
    core_min_size: int = 2,
    weak_threshold: float | None = None,
    neighbor_backend: str = DEFAULT_NEIGHBOR_BACKEND,
    ivf_nlist: int | None = None,
    ivf_nprobe: int | None = None,
) -> Tuple[List[List[int]], Dict[str, Any]]:
    """Build a two-tier mutual top-k graph and return connected components.

    Mutual edges at or above ``threshold`` are strong identity edges that form
    dense cores. Weaker mutual edges down to ``weak_threshold`` (default
    ``threshold - DEFAULT_WEAK_MARGIN``) may attach a singleton to exactly one
    core, or pair two singletons that point exclusively at each other. A weak
    edge never merges two multi-face components, so one borderline face cannot
    bridge unrelated identities. Like Immich's DBSCAN core-point rule, only
    cores with at least ``core_min_size`` faces (including the face itself)
    absorb weak attachments; valid exclusive 2-photo pairs are still kept.
    ``strong_margin`` is accepted for backwards compatibility and ignored.
    """
    started = time.perf_counter()
    count = int(vectors.shape[0])
    if neighbor_backend not in VALID_NEIGHBOR_BACKENDS:
        raise ValueError(
            f"neighbor_backend must be one of {VALID_NEIGHBOR_BACKENDS}"
        )
    strong_threshold = min(0.999, float(threshold))
    if weak_threshold is None:
        weak_floor = max(0.0, strong_threshold - DEFAULT_WEAK_MARGIN)
    else:
        weak_floor = max(0.0, min(strong_threshold, float(weak_threshold)))
    if count == 0:
        return [], {
            "neighbors": 0,
            "candidates": 0,
            "mutual_edges": 0,
            "strong_edges": 0,
            "weak_edges": 0,
            "weak_attachments": 0,
            "strong_threshold": round(strong_threshold, 6),
            "weak_threshold": round(weak_floor, 6),
            "neighbor_backend": neighbor_backend,
            "seconds": 0.0,
        }
    use_ivf = neighbor_backend == "ivf" or (
        neighbor_backend == "auto" and count >= AUTO_IVF_MIN_FACES
    )
    index_info: Dict[str, Any] | None = None
    if use_ivf:
        from face_core.neighbor_index import build_ivf_index

        index = build_ivf_index(
            vectors,
            nlist=ivf_nlist,
            nprobe=ivf_nprobe,
        )
        indices, similarities = index.top_k(k_neighbors)
        index_info = dict(index.build_info)
        used_backend = "ivf"
    else:
        indices, similarities = _top_k_neighbors(vectors, k_neighbors)
        used_backend = "exact"
    k_eff = int(indices.shape[1])
    valid = similarities >= weak_floor
    neighbor_sets = [
        set(indices[row][valid[row]].tolist()) for row in range(count)
    ]
    candidates = int(valid.sum())

    parent = list(range(count))
    sizes = [1] * count
    member_sets: List[set[int]] | None = None
    forbidden_sets: List[set[int]] | None = None
    if forbidden_by_index:
        member_sets = [{index} for index in range(count)]
        forbidden_sets = [
            set(forbidden_by_index.get(index, ())) for index in range(count)
        ]

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union_safe(left: int, right: int) -> bool:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return False
        if forbidden_sets is not None and member_sets is not None:
            if (member_sets[left_root] & forbidden_sets[right_root]) or (
                member_sets[right_root] & forbidden_sets[left_root]
            ):
                return False
        if sizes[left_root] < sizes[right_root]:
            left_root, right_root = right_root, left_root
        parent[right_root] = left_root
        sizes[left_root] += sizes[right_root]
        if forbidden_sets is not None and member_sets is not None:
            member_sets[left_root] |= member_sets[right_root]
            forbidden_sets[left_root] |= forbidden_sets[right_root]
        return True

    mutual_edges = 0
    strong_edges = 0
    weak_edges: List[Tuple[int, int]] = []
    for left in range(count):
        for right in neighbor_sets[left]:
            if right <= left or left not in neighbor_sets[right]:
                continue
            mutual_edges += 1
            similarity = float(np.dot(vectors[left], vectors[right]))
            if similarity >= strong_threshold:
                strong_edges += 1
                union_safe(left, right)
            else:
                weak_edges.append((left, right))

    # Collect distinct core targets of remaining singleton components via weak
    # edges. A singleton with weak edges to two different cores is ambiguous
    # and stays ungrouped instead of bridging them.
    weak_targets: List[set[int]] = [set() for _ in range(count)]
    for left, right in weak_edges:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            continue
        if sizes[left_root] == 1:
            weak_targets[left].add(right_root)
        if sizes[right_root] == 1:
            weak_targets[right].add(left_root)

    weak_attachments = 0
    # Phase 1: attach unambiguous singletons to multi-face cores.
    for index in range(count):
        if sizes[find(index)] != 1:
            continue
        targets = weak_targets[index]
        if len(targets) != 1:
            continue
        target_root = find(next(iter(targets)))
        if (
            target_root == find(index)
            or sizes[target_root] < max(2, int(core_min_size))
        ):
            continue
        if union_safe(index, target_root):
            weak_attachments += 1
    # Phase 2: pair remaining singletons only when both point exclusively to
    # each other (valid 2-photo identities with borderline similarity).
    for index in range(count):
        if sizes[find(index)] != 1:
            continue
        targets = weak_targets[index]
        if len(targets) != 1:
            continue
        target = next(iter(targets))
        target_root = find(target)
        index_root = find(index)
        if target_root == index_root or sizes[target_root] != 1:
            continue
        if weak_targets[target] != {index_root}:
            continue
        if union_safe(index, target):
            weak_attachments += 1

    components: Dict[int, List[int]] = {}
    for index in range(count):
        components.setdefault(find(index), []).append(index)
    raw_groups = sorted(
        (sorted(members) for members in components.values()),
        key=lambda members: members[0],
    )
    bridge_split_threshold = max(0.0, float(threshold) - 0.15)
    groups, bridges_removed = _split_articulation_bridges(
        raw_groups,
        vectors,
        neighbor_sets,
        bridge_split_threshold,
    )
    return groups, {
        "neighbors": k_eff,
        "candidates": candidates,
        "mutual_edges": mutual_edges,
        "strong_edges": strong_edges,
        "weak_edges": len(weak_edges),
        "weak_attachments": weak_attachments,
        "strong_threshold": round(strong_threshold, 6),
        "weak_threshold": round(weak_floor, 6),
        "bridge_removed": bridges_removed,
        "components": len(groups),
        "neighbor_backend": used_backend,
        "index": index_info,
        "top_similarities": similarities[:, 0].copy() if k_eff else np.zeros(count, dtype=np.float32),
        "seconds": round(time.perf_counter() - started, 6),
    }


def _split_articulation_bridges(
    groups: List[List[int]],
    vectors: np.ndarray,
    neighbor_sets: List[set[int]],
    split_threshold: float,
    max_rounds: int = 3,
) -> Tuple[List[List[int]], int]:
    """Detach single faces that bridge two otherwise unrelated identities.

    A bridge face is an articulation point of the mutual graph whose removal
    leaves at least two sizeable parts with clearly different centroids
    (cross-centroid similarity below ``split_threshold``). Genuine members of
    one identity stay attached because the remaining parts are still similar.
    """
    big_groups = [members for members in groups if len(members) >= 5]
    if not big_groups:
        return groups, 0
    group_of: Dict[int, int] = {}
    for group_index, members in enumerate(big_groups):
        for member in members:
            group_of[member] = group_index
    # Mutually connected edges restricted to each final component. Skipped
    # weak edges between different components must not reconnect them here.
    adjacency: Dict[int, set[int]] = {}
    for member in group_of:
        adjacency[member] = {
            other
            for other in neighbor_sets[member]
            if member in neighbor_sets[other]
            and group_of.get(other) == group_of[member]
        }

    removed: set[int] = set()
    for _ in range(max(1, int(max_rounds))):
        active = set(group_of) - removed
        active_groups: List[List[int]] = []
        seen: set[int] = set()
        for start in sorted(active):
            if start in seen:
                continue
            seen.add(start)
            stack = [start]
            component: List[int] = []
            while stack:
                node = stack.pop()
                component.append(node)
                for other in adjacency[node]:
                    if other in active and other not in seen:
                        seen.add(other)
                        stack.append(other)
            active_groups.append(component)

        flagged: set[int] = set()
        for component in active_groups:
            if len(component) < 5:
                continue
            allowed = set(component)
            for bridge in _articulation_points(component, adjacency, allowed):
                # Collect the connected parts that remain after removing the
                # articulation point, starting from its direct neighbours.
                visited = {bridge}
                parts: List[List[int]] = []
                for neighbor in adjacency[bridge]:
                    if neighbor not in allowed or neighbor in visited:
                        continue
                    visited.add(neighbor)
                    stack = [neighbor]
                    part: List[int] = []
                    while stack:
                        node = stack.pop()
                        part.append(node)
                        for other in adjacency[node]:
                            if other in allowed and other not in visited:
                                visited.add(other)
                                stack.append(other)
                    parts.append(part)
                substantial = [part for part in parts if len(part) >= 2]
                if len(substantial) < 2:
                    continue
                centroids = []
                for part in substantial:
                    mean = vectors[part].mean(axis=0)
                    norm = float(np.linalg.norm(mean))
                    centroids.append(mean / norm if norm > 0 else mean)
                centroid_matrix = np.stack(centroids).astype(np.float32, copy=False)
                similarities = centroid_matrix @ centroid_matrix.T
                min_cross = float(similarities.min())
                if min_cross < float(split_threshold):
                    flagged.add(bridge)
        if not flagged:
            break
        removed |= flagged

    if not removed:
        return groups, 0
    # Replace the affected large components with the pieces that remain after
    # removing bridge nodes. Removed nodes become singletons.
    remaining_by_component: Dict[int, List[List[int]]] = {}
    for group_index, members in enumerate(big_groups):
        remaining = [member for member in members if member not in removed]
        if not remaining:
            remaining_by_component[group_index] = []
            continue
        active = set(remaining)
        seen = set()
        pieces: List[List[int]] = []
        for start in sorted(remaining):
            if start in seen:
                continue
            seen.add(start)
            stack = [start]
            piece: List[int] = []
            while stack:
                node = stack.pop()
                piece.append(node)
                for other in adjacency[node]:
                    if other in active and other not in seen:
                        seen.add(other)
                        stack.append(other)
            pieces.append(sorted(piece))
        remaining_by_component[group_index] = pieces

    result: List[List[int]] = [
        members for members in groups if len(members) < 5
    ]
    for group_index in range(len(big_groups)):
        result.extend(remaining_by_component.get(group_index, []))
    for bridge in sorted(removed):
        result.append([bridge])
    result.sort(key=lambda members: members[0])
    return result, len(removed)


def _articulation_points(
    nodes: Sequence[int],
    adjacency: Mapping[int, set[int]],
    allowed: set[int],
) -> set[int]:
    """Iterative Tarjan articulation-point search (no recursion limit issues)."""
    discovery: Dict[int, int] = {}
    low: Dict[int, int] = {}
    parent: Dict[int, int | None] = {}
    child_count: Dict[int, int] = {}
    articulation: set[int] = set()
    timer = 0
    for start in nodes:
        if start in discovery:
            continue
        parent[start] = None
        discovery[start] = low[start] = timer
        timer += 1
        stack = [(start, iter(adjacency.get(start, ())))]
        while stack:
            node, neighbors = stack[-1]
            try:
                other = next(neighbors)
            except StopIteration:
                stack.pop()
                node_parent = parent.get(node)
                if node_parent is not None:
                    if low[node] < low[node_parent]:
                        low[node_parent] = low[node]
                    if (
                        parent.get(node_parent) is not None
                        and low[node] >= discovery[node_parent]
                    ):
                        articulation.add(node_parent)
                elif child_count.get(node, 0) > 1:
                    articulation.add(node)
                continue
            if other not in allowed:
                continue
            if other not in discovery:
                parent[other] = node
                child_count[node] = child_count.get(node, 0) + 1
                discovery[other] = low[other] = timer
                timer += 1
                stack.append((other, iter(adjacency.get(other, ()))))
            elif other != parent.get(node):
                if discovery[other] < low[node]:
                    low[node] = discovery[other]
    return articulation


def _cluster_pair_cohesion(cluster: Sequence[ClusterMember]) -> float:
    """Return the mean pairwise cosine similarity of a cluster."""
    count = len(cluster)
    if count < 2:
        return 1.0
    vectors = np.stack([vector for _, vector in cluster]).astype(
        np.float32, copy=False
    )
    total = vectors.sum(axis=0, dtype=np.float64)
    return float((np.dot(total, total) - count) / (count * (count - 1)))


def _apply_precision_guard(
    members: List[List[ClusterMember]],
    *,
    threshold: float,
    core_min_size: int,
    k_neighbors: int,
    forbidden: Dict[str, set[str]] | None = None,
    must_pairs: set[Tuple[str, str]] | None = None,
    min_cluster_size: int = PRECISION_GUARD_MIN_CLUSTER_SIZE,
    cohesion_threshold: float = PRECISION_GUARD_COHESION_THRESHOLD,
    regroup_threshold: float = PRECISION_GUARD_REGROUP_THRESHOLD,
    weak_pair_similarity: float = PRECISION_GUARD_WEAK_PAIR_SIMILARITY,
) -> Tuple[List[List[ClusterMember]], Dict[str, Any]]:
    """Apply precision-first guards to questionable clusters.

    Two guards keep lookalike identities apart without raising the global
    grouping threshold for normal clusters:

    * A cluster with at least ``min_cluster_size`` faces whose mean pairwise
      similarity is below ``cohesion_threshold`` is regrouped with the
      stricter ``regroup_threshold`` (default 0.72). The resulting coherent
      subgroups are kept; separated faces stay singletons for review.
    * An isolated two-face cluster below ``weak_pair_similarity`` is dissolved
      into two singletons instead of presenting a doubtful pair as a person.

    Clusters containing a user-confirmed must-link pair are never split, and
    cannot-link pairs stay separated in the strict regrouping pass.
    """
    info: Dict[str, Any] = {
        "clusters_before": len(members),
        "clusters_after": len(members),
        "large_clusters_regrouped": 0,
        "weak_pairs_dissolved": 0,
        "faces_separated": 0,
    }
    if not members:
        return members, info
    locked = {face_id for pair in sorted(must_pairs or ()) for face_id in pair}
    strict_threshold = min(0.999, max(float(threshold), float(regroup_threshold)))

    result: List[List[ClusterMember]] = []
    for cluster in members:
        count = len(cluster)
        if count < 2:
            result.append(cluster)
            continue
        cluster_ids = {face_id for face_id, _ in cluster}
        if locked and (cluster_ids & locked):
            result.append(cluster)
            continue
        if count == 2:
            similarity = float(np.dot(cluster[0][1], cluster[1][1]))
            if similarity < float(weak_pair_similarity):
                result.extend([[cluster[0]], [cluster[1]]])
                info["weak_pairs_dissolved"] += 1
                info["faces_separated"] += 2
                continue
            result.append(cluster)
            continue
        if count < int(min_cluster_size):
            result.append(cluster)
            continue
        if _cluster_pair_cohesion(cluster) >= float(cohesion_threshold):
            result.append(cluster)
            continue

        vectors = np.stack([vector for _, vector in cluster]).astype(
            np.float32, copy=False
        )
        local_index = {
            face_id: index for index, (face_id, _) in enumerate(cluster)
        }
        forbidden_by_index: Dict[int, set[int]] | None = None
        if forbidden:
            local_blocked: Dict[int, set[int]] = {}
            for index, (face_id, _) in enumerate(cluster):
                blocked = {
                    local_index[other]
                    for other in forbidden.get(face_id, ())
                    if other in local_index
                }
                if blocked:
                    local_blocked[index] = blocked
            if local_blocked:
                forbidden_by_index = local_blocked
        strict_k = max(1, min(int(k_neighbors), count - 1))
        components, _graph_info = _mutual_graph_components(
            vectors,
            strict_k,
            strict_threshold,
            forbidden_by_index,
            core_min_size=core_min_size,
            weak_threshold=strict_threshold,
        )
        if len(components) <= 1:
            result.append(cluster)
            continue
        for component in components:
            result.append([cluster[index] for index in component])
        info["large_clusters_regrouped"] += 1
        info["faces_separated"] += count - max(len(component) for component in components)

    info["clusters_after"] = len(result)
    return result, info


def group_embeddings(
    face_ids: Sequence[str],
    embeddings: Sequence[np.ndarray],
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
    must_link: ConstraintPairs | None = None,
    cannot_link: ConstraintPairs | None = None,
    k_neighbors: int = DEFAULT_NEIGHBOR_COUNT,
    weak_threshold: float | None = None,
    neighbor_backend: str = DEFAULT_NEIGHBOR_BACKEND,
    ivf_nlist: int | None = None,
    ivf_nprobe: int | None = None,
    cohesion_guard: bool = True,
) -> List[Dict[str, Any]]:
    """Group unit-length embeddings into identity clusters (mutual kNN graph)."""
    return group_embeddings_staged(
        face_ids,
        embeddings,
        threshold=threshold,
        margin=margin,
        core_min_size=core_min_size,
        must_link=must_link,
        cannot_link=cannot_link,
        include_proposals=False,
        k_neighbors=k_neighbors,
        weak_threshold=weak_threshold,
        neighbor_backend=neighbor_backend,
        ivf_nlist=ivf_nlist,
        ivf_nprobe=ivf_nprobe,
        cohesion_guard=cohesion_guard,
    )["groups"]


def group_embeddings_staged(
    face_ids: Sequence[str],
    embeddings: Sequence[np.ndarray],
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
    must_link: ConstraintPairs | None = None,
    cannot_link: ConstraintPairs | None = None,
    include_proposals: bool = True,
    k_neighbors: int = DEFAULT_NEIGHBOR_COUNT,
    weak_threshold: float | None = None,
    refine: bool = True,
    attach_tolerance: float = DEFAULT_ATTACH_TOLERANCE,
    pair_recovery_margin: float | None = None,
    neighbor_backend: str = DEFAULT_NEIGHBOR_BACKEND,
    ivf_nlist: int | None = None,
    ivf_nprobe: int | None = None,
    cohesion_guard: bool = True,
) -> Dict[str, Any]:
    """Run the grouping pipeline and return groups plus diagnostics.

    Two faces are connected when their cosine similarity reaches the weak
    threshold and each face ranks the other among its top ``k_neighbors``
    neighbours (mutual kNN). Strong mutual edges (similarity >= ``threshold``)
    form identity cores; weak mutual edges (>= ``weak_threshold``, default
    ``threshold - 0.09``) only attach an unambiguous singleton to a core with
    at least ``core_min_size`` faces or form an exclusive singleton pair,
    never merging two multi-face cores. This adopts Immich's density core /
    minFaces idea while avoiding greedy centroid chaining and single-linkage
    bridges that produced mixed clusters when low-quality detections connected
    unrelated identities.

    ``must_link`` pairs (user-confirmed same person) keep their faces in one
    cluster even below the threshold. ``cannot_link`` pairs (user-confirmed
    different people) are never grouped together, including transitively.
    When both constraints contradict each other, ``cannot_link`` wins.

    ``core_min_size`` is the minimum strong-core size (including the face
    itself) that may absorb weak-edge singletons, inspired by Immich's
    ``minFaces`` core-point rule. Exclusive 2-photo pairs remain valid.
    ``weak_threshold`` overrides the weak-edge floor explicitly; by default it
    is ``threshold - DEFAULT_WEAK_MARGIN`` (0.36 for the calibrated 0.45 core
    threshold). ``margin`` is the centroid ambiguity margin for incremental
    assignment. ``k_neighbors`` bounds the graph degree and is clamped to
    ``n - 1``.

    ``refine`` enables stage D: unambiguous singleton faces may attach to a
    larger core cluster down to ``threshold - attach_tolerance`` (default
    0.015; 0.02 also improved the Nextcloud benchmark equally but caused one
    extra synthetic small-identity false merge) while respecting must-link
    locks and cannot-link constraints. Already multi-face clusters are never
    split by this step. ``pair_recovery_margin`` (default
    ``None``/off) optionally recovers exclusive mutual-best singleton pairs
    down to ``weak_threshold - DEFAULT_PAIR_RECOVERY_DROP``.
    ``neighbor_backend`` selects ``"auto"`` (default: exact below
    ``AUTO_IVF_MIN_FACES`` valid faces and IVF at/above it), ``"exact"``, or
    ``"ivf"`` for the memory-bounded approximate index.

    ``cohesion_guard`` enables a precision-first post-pass (default on): very
    large clusters with low mean pairwise similarity are regrouped at the
    stricter 0.72 threshold, and isolated two-face pairs below 0.50 cosine are
    left as singletons for manual review. User-confirmed must-link clusters
    are never split.

    Stages:
      A input_validation: normalize valid vectors, skip invalid or
        mixed-dimension rows and sort deterministically
      B neighbor_graph: bounded exact or IVF top-k cosine neighbour search
        and mutual edge construction
      C graph_components: connected components with cannot-link checks
      E constraint_application: learned must-link/cannot-link constraints
      D cluster_refinement: must-link-safe bounded core attachment and
        optional singleton-pair recovery
      G cohesion_guard: split large low-cohesion clusters and dissolve
        weak two-face pairs
      F proposal_generation: merge and split review proposals (optional)

    Input order is fixed by face ID and results are deterministic. Returned
    clusters include singletons; callers decide which minimum size to show.
    """
    stages: Dict[str, Dict[str, Any]] = {}
    started = time.perf_counter()
    face_count_in = len(face_ids)

    if len(face_ids) != len(embeddings):
        raise ValueError("face_ids and embeddings must have the same length")

    raw_items: List[ClusterMember] = []
    skipped_invalid = 0
    for face_id, embedding in zip(face_ids, embeddings):
        vector = normalise_embedding(embedding)
        if (
            vector.size == 0
            or not np.all(np.isfinite(vector))
            or not np.any(vector)
        ):
            skipped_invalid += 1
            continue
        raw_items.append((str(face_id), vector))
    raw_items.sort(key=lambda item: item[0])

    items: List[ClusterMember] = []
    skipped_dimension = 0
    if raw_items:
        dimension_counts: Dict[int, int] = {}
        first_seen: Dict[int, int] = {}
        for index, (_, vector) in enumerate(raw_items):
            dimension = int(vector.shape[0])
            dimension_counts[dimension] = dimension_counts.get(dimension, 0) + 1
            first_seen.setdefault(dimension, index)
        dimension = max(
            dimension_counts,
            key=lambda value: (dimension_counts[value], -first_seen[value]),
        )
        items = [
            (face_id, vector)
            for face_id, vector in raw_items
            if int(vector.shape[0]) == dimension
        ]
        skipped_dimension = len(raw_items) - len(items)

    stages["A_input"] = {
        "faces_in": face_count_in,
        "faces_valid": len(items),
        "skipped_invalid": skipped_invalid,
        "skipped_dimension": skipped_dimension,
        "dimension": int(items[0][1].shape[0]) if items else 0,
        "seconds": round(time.perf_counter() - started, 6),
    }
    if not items:
        return {
            "groups": [],
            "stages": stages,
            "merge_proposals": [],
            "split_proposals": [],
            "diagnostics": {"faces_in": face_count_in, "clusters": 0},
        }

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

    face_count = len(items)
    graph_matrix = np.stack([vector for _, vector in items]).astype(
        np.float32, copy=False
    )
    index_of = {
        face_id: index for index, (face_id, _) in enumerate(items)
    }
    forbidden_by_index: Dict[int, set[int]] | None = None
    if forbidden:
        forbidden_by_index = {}
        for face_id, blocked_ids in forbidden.items():
            index = index_of.get(face_id)
            if index is None:
                continue
            blocked_indices = {
                index_of[other] for other in blocked_ids if other in index_of
            }
            if blocked_indices:
                forbidden_by_index[index] = blocked_indices

    graph_started = time.perf_counter()
    effective_weak_threshold = (
        max(0.0, min(float(threshold), float(weak_threshold)))
        if weak_threshold is not None
        else max(0.0, float(threshold) - DEFAULT_WEAK_MARGIN)
    )
    components, graph_info = _mutual_graph_components(
        graph_matrix,
        k_neighbors,
        threshold,
        forbidden_by_index,
        core_min_size=core_min_size,
        weak_threshold=effective_weak_threshold,
        neighbor_backend=neighbor_backend,
        ivf_nlist=ivf_nlist,
        ivf_nprobe=ivf_nprobe,
    )
    graph_elapsed = time.perf_counter() - graph_started
    stages["B_neighbor_graph"] = {
        "neighbors": int(graph_info["neighbors"]),
        "candidate_edges": int(graph_info["candidates"]),
        "mutual_edges": int(graph_info["mutual_edges"]),
        "strong_edges": int(graph_info.get("strong_edges", 0)),
        "weak_edges": int(graph_info.get("weak_edges", 0)),
        "weak_attachments": int(graph_info.get("weak_attachments", 0)),
        "bridge_removed": int(graph_info.get("bridge_removed", 0)),
        "threshold": float(threshold),
        "strong_threshold": float(graph_info.get("strong_threshold", threshold)),
        "weak_threshold": float(graph_info.get("weak_threshold", effective_weak_threshold)),
        "neighbor_backend": graph_info.get("neighbor_backend", "exact"),
        "index": graph_info.get("index"),
        "seconds": round(float(graph_info["seconds"]), 6),
    }
    members: List[List[ClusterMember]] = [
        [items[index] for index in component] for component in components
    ]
    stages["C_graph_components"] = {
        "clusters": len(members),
        "singletons": sum(1 for cluster in members if len(cluster) == 1),
        "seconds": round(
            max(0.0, graph_elapsed - float(graph_info["seconds"])), 6
        ),
    }

    constraint_started = time.perf_counter()
    clusters_before_constraints = len(members)
    members = _apply_must_link(members, must_pairs, forbidden)
    stages["E_constraint_application"] = {
        "must_link_pairs": len(must_pairs),
        "cannot_link_pairs": len(cannot_pairs),
        "clusters_before": clusters_before_constraints,
        "clusters_after": len(members),
        "seconds": round(time.perf_counter() - constraint_started, 6),
    }

    refinement_started = time.perf_counter()
    if refine and core_min_size > 1 and len(members) >= 2:
        top_similarities = graph_info.get("top_similarities")
        max_affinity: Dict[str, float] | None = None
        if top_similarities is not None:
            max_affinity = {
                face_id: float(top_similarities[index])
                for index, (face_id, _) in enumerate(items)
                if index < len(top_similarities)
            }
        members, refinement_info = _refine_staged_clusters(
            members,
            threshold=threshold,
            margin=margin,
            core_min_size=core_min_size,
            weak_threshold=effective_weak_threshold,
            forbidden=forbidden,
            must_pairs=must_pairs,
            attach_tolerance=attach_tolerance,
            recovery_margin=pair_recovery_margin,
            max_affinity=max_affinity,
        )
        stages["D_cluster_refinement"] = {
            **refinement_info,
            "skipped": False,
            "seconds": round(time.perf_counter() - refinement_started, 6),
        }
    else:
        stages["D_cluster_refinement"] = {
            "skipped": True,
            "seconds": round(time.perf_counter() - refinement_started, 6),
        }

    guard_started = time.perf_counter()
    if cohesion_guard and members:
        members, guard_info = _apply_precision_guard(
            members,
            threshold=threshold,
            core_min_size=core_min_size,
            k_neighbors=k_neighbors,
            forbidden=forbidden,
            must_pairs=must_pairs,
        )
        stages["G_cohesion_guard"] = {
            **guard_info,
            "skipped": False,
            "seconds": round(time.perf_counter() - guard_started, 6),
        }
    else:
        stages["G_cohesion_guard"] = {
            "skipped": True,
            "seconds": round(time.perf_counter() - guard_started, 6),
        }

    groups = []
    vector_by_id = {face_id: vector for face_id, vector in items}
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

    proposal_started = time.perf_counter()
    if include_proposals:
        proposal_groups = []
        for group in groups:
            centroid = group["centroid"]
            proposal_groups.append({
                "face_ids": group["face_ids"],
                "centroid": centroid,
                "mean_similarity": group["mean_similarity"],
                "min_similarity": group["min_similarity"],
                "faces": [
                    {
                        "face_id": face_id,
                        "group_similarity": float(np.dot(vector_by_id[face_id], centroid)),
                    }
                    for face_id in group["face_ids"]
                ],
            })
        merge_proposals = propose_cluster_merges(
            proposal_groups, threshold, forbidden_pairs=cannot_pairs
        )
        split_proposals = propose_cluster_splits(proposal_groups, threshold)
        stages["F_proposal_generation"] = {
            "merge_proposals": len(merge_proposals),
            "split_proposals": len(split_proposals),
            "skipped": False,
            "seconds": round(time.perf_counter() - proposal_started, 6),
        }
    else:
        merge_proposals = []
        split_proposals = []
        stages["F_proposal_generation"] = {
            "merge_proposals": 0,
            "split_proposals": 0,
            "skipped": True,
            "seconds": round(time.perf_counter() - proposal_started, 6),
        }
    return {
        "groups": groups,
        "stages": stages,
        "merge_proposals": merge_proposals,
        "split_proposals": split_proposals,
        "diagnostics": {
            "algorithm": "mutual_knn_graph",
            "faces_in": face_count_in,
            "faces_valid": len(items),
            "skipped_invalid": skipped_invalid,
            "skipped_dimension": skipped_dimension,
            "clusters": len(groups),
            "total_seconds": round(time.perf_counter() - started, 6),
            "threshold": float(threshold),
            "weak_threshold": float(effective_weak_threshold),
            "margin": float(margin),
            "core_min_size": int(core_min_size),
            "k_neighbors": int(graph_info["neighbors"]),
            "mutual_edges": int(graph_info["mutual_edges"]),
        },
    }


def _normalise_known_vectors(
    vectors: Sequence[np.ndarray], dimension: int | None = None
) -> List[np.ndarray]:
    """Normalise valid vectors and drop invalid or wrong-dimension rows."""
    result: List[np.ndarray] = []
    for embedding in vectors:
        vector = normalise_embedding(embedding)
        if vector.size == 0 or not np.all(np.isfinite(vector)) or not np.any(vector):
            continue
        if dimension is not None and int(vector.shape[0]) != int(dimension):
            continue
        result.append(vector)
    return result


def assign_new_faces_incremental(
    existing_clusters: Any | None,
    new_face_ids: Sequence[str],
    new_embeddings: Sequence[np.ndarray],
    *,
    ungrouped_face_ids: Sequence[str] = (),
    ungrouped_embeddings: Sequence[np.ndarray] = (),
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
    min_votes: int = 2,
    k_neighbors: int = DEFAULT_NEIGHBOR_COUNT,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
    weak_threshold: float | None = None,
    create_groups: bool = True,
    cohesion_guard: bool = True,
) -> Dict[str, Any]:
    """Plan incremental assignments while preserving existing clusters.

    ``existing_clusters`` maps a caller-defined cluster key (for example the
    Nextcloud cluster ID) to either a sequence of member embeddings or a
    mapping with ``members``/``embeddings`` and an optional precomputed
    ``centroid``. Existing clusters are never split or merged here.

    A new face joins an existing cluster only when at least ``min_votes`` of
    its members (all members for size-2 clusters, one for a singleton) are at
    least ``threshold`` similar and its centroid match clearly beats the next
    candidate by ``margin``. This multi-member vote is the incremental analogue
    of Immich's minimum-match rule and prevents one ambiguous face from
    dragging a new identity into the wrong person.

    Remaining new faces are grouped together with candidate existing ungrouped
    faces using the same two-tier mutual-kNN graph as batch grouping, so
    identities that arrive across upload batches can still form a new cluster.
    The graph uses ``threshold`` as core similarity, ``weak_threshold``
    (default ``threshold - 0.09``) for weak attachments and ``core_min_size``
    as the minimum strong core size (Immich ``minFaces`` semantics). Returned
    ``new_groups`` may contain existing ungrouped face IDs as well as new ones;
    the caller assigns all returned IDs. Singletons are not returned as groups;
    unmatched new faces are listed in ``unmatched_new``.

    With ``create_groups=False`` the call only attaches faces to existing
    clusters (used for Immich-style periodic re-matching of ungrouped faces)
    and skips mutual-kNN grouping of unattached faces.

    Results:
      existing_assignments: ``{new_face_id: cluster_key}``
      new_groups: list of group dicts (``face_ids``, ``centroid``,
        ``mean_similarity``, ``min_similarity``)
      unmatched_new: face IDs that joined neither an existing cluster nor a
        new multi-face group
      diagnostics: counts and timing information
    """
    started = time.perf_counter()
    if len(new_face_ids) != len(new_embeddings):
        raise ValueError("new_face_ids and new_embeddings must have the same length")
    if len(ungrouped_face_ids) != len(ungrouped_embeddings):
        raise ValueError(
            "ungrouped_face_ids and ungrouped_embeddings must have the same length"
        )

    new_valid_ids: List[str] = []
    new_valid_vectors: List[np.ndarray] = []
    dimension: int | None = None
    for raw_id, embedding in zip(new_face_ids, new_embeddings):
        vector = normalise_embedding(embedding)
        if vector.size == 0 or not np.all(np.isfinite(vector)) or not np.any(vector):
            continue
        if dimension is None:
            dimension = int(vector.shape[0])
        elif int(vector.shape[0]) != dimension:
            continue
        new_valid_ids.append(str(raw_id))
        new_valid_vectors.append(vector)

    cluster_keys: List[Any] = []
    cluster_centroids: List[np.ndarray] = []
    cluster_members: Dict[Any, List[np.ndarray]] = {}
    for key, value in (existing_clusters or {}).items():
        raw_members: Any
        raw_centroid: Any = None
        if isinstance(value, Mapping):
            # Avoid truth-value tests on numpy arrays/tensors: a non-empty
            # array raises "truth value is ambiguous" in Python.
            raw_members = value.get("members")
            if raw_members is None:
                raw_members = value.get("embeddings")
            if raw_members is None:
                raw_members = []
            raw_centroid = value.get("centroid")
        else:
            raw_members = value if value is not None else []
        if dimension is None:
            for candidate in raw_members:
                probe = normalise_embedding(candidate)
                if probe.size and np.all(np.isfinite(probe)) and np.any(probe):
                    dimension = int(probe.shape[0])
                    break
        if dimension is None:
            continue
        members = _normalise_known_vectors(raw_members, dimension)
        if not members:
            continue
        centroid = (
            normalise_embedding(raw_centroid)
            if raw_centroid is not None
            else centroid_of(members)
        )
        if (
            centroid.size != dimension
            or not np.all(np.isfinite(centroid))
            or not np.any(centroid)
        ):
            centroid = centroid_of(members)
        cluster_keys.append(key)
        cluster_centroids.append(centroid.astype(np.float32, copy=False))
        cluster_members[key] = members

    existing_assignments: Dict[str, Any] = {}
    effective_weak_threshold = (
        max(0.0, min(float(threshold), float(weak_threshold)))
        if weak_threshold is not None
        else max(0.0, float(threshold) - DEFAULT_WEAK_MARGIN)
    )
    diagnostics: Dict[str, Any] = {
        "new_faces": len(new_valid_ids),
        "existing_clusters": len(cluster_keys),
        "attached_existing": 0,
        "ungrouped_candidates": 0,
        "new_groups": 0,
        "unmatched_new": 0,
        "threshold": float(threshold),
        "weak_threshold": float(effective_weak_threshold),
        "margin": float(margin),
        "min_votes": int(min_votes),
        "core_min_size": int(core_min_size),
        "create_groups": bool(create_groups),
    }

    if not new_valid_ids:
        diagnostics["seconds"] = round(time.perf_counter() - started, 6)
        return {
            "existing_assignments": existing_assignments,
            "new_groups": [],
            "unmatched_new": [],
            "diagnostics": diagnostics,
        }

    assert dimension is not None
    new_matrix = np.stack(new_valid_vectors).astype(np.float32, copy=False)

    # 1) Attach new faces to existing clusters with a multi-member vote.
    attached_indices: set[int] = set()
    if cluster_keys:
        centroid_matrix = np.stack(cluster_centroids).astype(np.float32, copy=False)
        centroid_sims = new_matrix @ centroid_matrix.T
        top_count = min(len(cluster_keys), max(8, int(min_votes) + 4))
        member_matrices: Dict[Any, np.ndarray] = {}
        for row_index, face_id in enumerate(new_valid_ids):
            row = centroid_sims[row_index]
            if len(cluster_keys) <= top_count:
                candidates = np.argsort(-row).tolist()
            else:
                shortlist = np.argpartition(row, -top_count)[-top_count:]
                candidates = shortlist[np.argsort(-row[shortlist])].tolist()
            valid_candidates: List[Tuple[float, int, int, float]] = []
            for candidate_index in candidates:
                centroid_similarity = float(row[candidate_index])
                if centroid_similarity < float(threshold) - 1e-6:
                    break
                key = cluster_keys[candidate_index]
                members = cluster_members[key]
                matrix = member_matrices.get(key)
                if matrix is None:
                    matrix = np.stack(members).astype(np.float32, copy=False)
                    member_matrices[key] = matrix
                member_similarities = matrix @ new_valid_vectors[row_index]
                votes = int(np.sum(member_similarities >= float(threshold)))
                required = min(max(1, int(min_votes)), len(members))
                if votes < required:
                    continue
                if centroid_similarity < float(threshold) - 1e-6:
                    continue
                valid_candidates.append(
                    (centroid_similarity, votes, candidate_index, float(member_similarities.max()))
                )
            if not valid_candidates:
                continue
            valid_candidates.sort(key=lambda item: (-item[0], -item[1], -item[3], item[2]))
            best = valid_candidates[0]
            if len(valid_candidates) > 1:
                second = valid_candidates[1]
                if best[0] - second[0] < float(margin):
                    continue
            existing_assignments[face_id] = cluster_keys[best[2]]
            attached_indices.add(row_index)
    diagnostics["attached_existing"] = len(existing_assignments)

    # 2) Group remaining new faces with nearby existing ungrouped faces.
    remaining_indices = [
        index for index in range(len(new_valid_ids)) if index not in attached_indices
    ]
    if not create_groups:
        unmatched_new = [new_valid_ids[index] for index in remaining_indices]
        diagnostics["unmatched_new"] = len(unmatched_new)
        diagnostics["seconds"] = round(time.perf_counter() - started, 6)
        return {
            "existing_assignments": existing_assignments,
            "new_groups": [],
            "unmatched_new": unmatched_new,
            "diagnostics": diagnostics,
        }
    ungrouped_valid_ids: List[str] = []
    ungrouped_valid_vectors: List[np.ndarray] = []
    for raw_id, embedding in zip(ungrouped_face_ids, ungrouped_embeddings):
        vector = normalise_embedding(embedding)
        if (
            vector.size != dimension
            or not np.all(np.isfinite(vector))
            or not np.any(vector)
        ):
            continue
        ungrouped_valid_ids.append(str(raw_id))
        ungrouped_valid_vectors.append(vector)

    candidate_old_indices: set[int] = set()
    if remaining_indices and ungrouped_valid_vectors:
        old_matrix = np.stack(ungrouped_valid_vectors).astype(np.float32, copy=False)
        remaining_matrix = new_matrix[remaining_indices]
        old_count = len(ungrouped_valid_ids)
        k_take = max(1, min(int(k_neighbors), old_count))
        block_rows = max(
            1, min(len(remaining_indices), NEIGHBOR_BLOCK_VALUES // max(1, old_count))
        )
        for start in range(0, len(remaining_indices), block_rows):
            stop = min(len(remaining_indices), start + block_rows)
            block = remaining_matrix[start:stop] @ old_matrix.T
            if old_count <= k_take:
                order = np.argsort(-block, axis=1)
            else:
                part = np.argpartition(block, -k_take, axis=1)[:, -k_take:]
                values = np.take_along_axis(block, part, axis=1)
                order = np.take_along_axis(
                    part, np.argsort(-values, axis=1), axis=1
                )
            for row_offset in range(stop - start):
                for old_index in order[row_offset].tolist():
                    if float(block[row_offset, old_index]) < effective_weak_threshold:
                        break
                    candidate_old_indices.add(old_index)
    diagnostics["ungrouped_candidates"] = len(candidate_old_indices)

    local_ids = [new_valid_ids[index] for index in remaining_indices]
    local_vectors = [new_valid_vectors[index] for index in remaining_indices]
    for old_index in sorted(candidate_old_indices):
        local_ids.append(ungrouped_valid_ids[old_index])
        local_vectors.append(ungrouped_valid_vectors[old_index])

    new_groups: List[Dict[str, Any]] = []
    grouped_new_ids: set[str] = set()
    if len(local_ids) >= 2:
        remaining_new_ids = set(local_ids[: len(remaining_indices)])
        staged = group_embeddings_staged(
            local_ids,
            local_vectors,
            threshold=threshold,
            margin=margin,
            core_min_size=core_min_size,
            include_proposals=False,
            k_neighbors=k_neighbors,
            weak_threshold=effective_weak_threshold,
            cohesion_guard=cohesion_guard,
        )
        for group in staged["groups"]:
            if len(group["face_ids"]) < 2:
                continue
            new_groups.append(group)
            grouped_new_ids.update(
                face_id for face_id in group["face_ids"] if face_id in remaining_new_ids
            )
    diagnostics["new_groups"] = len(new_groups)
    unmatched_new = [
        new_valid_ids[index]
        for index in remaining_indices
        if new_valid_ids[index] not in grouped_new_ids
    ]
    diagnostics["unmatched_new"] = len(unmatched_new)
    diagnostics["seconds"] = round(time.perf_counter() - started, 6)
    return {
        "existing_assignments": existing_assignments,
        "new_groups": new_groups,
        "unmatched_new": unmatched_new,
        "diagnostics": diagnostics,
    }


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

    # Compare centroids in bounded row blocks and keep only the best proposals
    # in a heap. Memory stays bounded and large group counts do not build an
    # N x N similarity matrix or a huge intermediate proposal list.
    best: List[Tuple[float, int, int]] = []
    block_values = 4_000_000
    block_rows = max(1, min(count, block_values // max(1, count)))
    for start in range(0, count - 1, block_rows):
        stop = min(count - 1, start + block_rows)
        block = matrix[start:stop] @ matrix[start:].T
        candidates = np.triu(np.ones(block.shape, dtype=bool), k=1)
        candidates &= (block >= lower) & (block < upper)
        if not np.any(candidates):
            continue
        rows, columns = np.nonzero(candidates)
        for row_offset, column_offset in zip(rows.tolist(), columns.tolist()):
            left = start + row_offset
            right = start + column_offset
            if forbidden and ((member_ids[left] & blocked[right]) or (member_ids[right] & blocked[left])):
                continue
            similarity = float(block[row_offset, column_offset])
            entry = (similarity, -left, -right)
            if len(best) < max_proposals:
                heapq.heappush(best, entry)
            elif entry > best[0]:
                heapq.heapreplace(best, entry)
    proposals = [
        {
            "left_index": left,
            "right_index": right,
            "left_face_ids": list(clusters[left].get("face_ids", [])),
            "right_face_ids": list(clusters[right].get("face_ids", [])),
            "similarity": similarity,
            "reason": "centroids are close but below the merge threshold",
        }
        for similarity, negative_left, negative_right in best
        for left, right in [(-negative_left, -negative_right)]
    ]
    proposals.sort(key=lambda item: (-item["similarity"], item["left_index"], item["right_index"]))
    return proposals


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
