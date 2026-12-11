"""Rigid, partial-observation-aware component registration in metric frames.

All poses map CAD coordinates to observation coordinates. Evaluation truth is
intentionally absent from the input records.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import combinations, permutations, product
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .alignment import ComponentGeometry, Prism, prism_from_points
from .geometry import finite_array
from .schema import CoordinateFrame, CoordinateUnit, RigidTransform


@dataclass(frozen=True)
class ObservedComponent:
    component_id: str
    points: np.ndarray
    frame: CoordinateFrame
    semantic_class: str | None = None
    confidence: float = 1.0
    point_indices: np.ndarray | None = None
    detection_box: dict | None = None
    pooled_features: np.ndarray | None = None

    def __post_init__(self):
        if not self.component_id:
            raise ValueError("observation component ID must be nonempty")
        points = finite_array(self.points, (None, 3), "observation points")
        if not len(points):
            raise ValueError("observation component must contain points")
        if not np.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError("observation confidence must be in [0, 1]")
        object.__setattr__(self, "points", points)
        if self.point_indices is not None:
            indices = np.asarray(self.point_indices)
            if indices.shape != (len(points),) or indices.dtype.kind not in 'iu' or np.any(indices < 0):
                raise ValueError("point indices must be nonnegative integers matching points")
            object.__setattr__(self, "point_indices", indices)

    @property
    def prism(self):
        return prism_from_points(self.component_id, self.points, self.frame)


@dataclass(frozen=True)
class AlignmentInput:
    sample_id: str
    references: tuple[ComponentGeometry, ...]
    observations: tuple[ObservedComponent, ...]
    observation_frame: CoordinateFrame
    mode: str
    initial_transform: RigidTransform | None = None
    initial_provenance: str | None = None

    def __post_init__(self):
        if self.mode not in ("controlled_geometry", "learned_perception"):
            raise ValueError("invalid alignment input mode")
        if not self.sample_id or not self.references:
            raise ValueError("sample ID and reference components are required")
        cad_frame = self.references[0].prism.frame
        if cad_frame.unit != CoordinateUnit.METRE or self.observation_frame.unit != CoordinateUnit.METRE:
            raise ValueError("alignment requires metric working frames")
        if any(c.prism.frame != cad_frame for c in self.references):
            raise ValueError("reference frames differ")
        if any(o.frame != self.observation_frame for o in self.observations):
            raise ValueError("observation frames differ")
        for objects in (self.references, self.observations):
            ids = [c.component_id for c in objects]
            if len(set(ids)) != len(ids):
                raise ValueError("component IDs must be unique within each input")
        for component in self.references:
            points = finite_array(component.surface_points, (None, 3), "reference surface points")
            if not len(points):
                raise ValueError("reference surface samples must be nonempty")
        if self.initial_transform is not None:
            if self.initial_provenance not in ("user", "sensor", "metadata", "identity"):
                raise ValueError("initial pose requires legitimate provenance")
            if self.initial_transform.source != cad_frame or self.initial_transform.target != self.observation_frame:
                raise ValueError("initial transform must map CAD to observation")
        elif self.initial_provenance is not None:
            raise ValueError("initial provenance requires a transform")


@dataclass(frozen=True)
class RegistrationConfig:
    distance_threshold: float = 0.15
    min_confidence: float = 0.0
    min_components: int = 3
    max_hypotheses: int = 1500
    max_iterations: int = 30
    coarse_distance_factor: float = 3.0
    trim_fraction: float = 0.8
    unmatched_cost: float = 1.0

    def __post_init__(self):
        if self.distance_threshold <= 0 or not np.isfinite(self.distance_threshold):
            raise ValueError("distance threshold must be positive")
        if not 0 < self.trim_fraction <= 1 or not 0 <= self.min_confidence <= 1:
            raise ValueError("invalid trim fraction or confidence")
        if self.min_components < 3 or self.max_hypotheses < 1 or self.max_iterations < 1 or self.unmatched_cost <= 0 or self.coarse_distance_factor < 1:
            raise ValueError("invalid registration limits")


def signed_permutations():
    """The 24 proper orientation-preserving signed axis permutations."""
    result = []
    for order in permutations(range(3)):
        for signs in product((-1, 1), repeat=3):
            matrix = np.eye(3)[:, order] * signs
            if np.linalg.det(matrix) > 0:
                result.append(matrix)
    return tuple(result)


def dimension_cost(reference: Prism, observed: Prism):
    """Penalize extents that exceed the reference, allowing partial geometry."""
    ref = np.sort(reference.dimensions)
    obs = np.sort(observed.dimensions)
    return float(np.maximum(obs - ref, 0).dot(np.ones(3)) / max(ref.sum(), 1e-12))


def _rigid(source, target, weights=None):
    if len(source) < 3:
        raise ValueError("at least three point correspondences are required")
    weights = np.ones(len(source)) if weights is None else np.asarray(weights)
    weights = weights / weights.sum()
    a = np.sum(source * weights[:, None], axis=0)
    b = np.sum(target * weights[:, None], axis=0)
    u, _, vt = np.linalg.svd(((source - a) * weights[:, None]).T @ (target - b))
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0:
        vt[-1] *= -1
        rotation = vt.T @ u.T
    matrix = np.eye(4)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = b - rotation @ a
    return matrix


def _assignment(data, prisms, trees, pose, config):
    n, m = len(data.observations), len(data.references)
    costs = np.full((n, m + n), config.unmatched_cost)
    details = {}
    rotation, translation = pose[:3, :3], pose[:3, 3]
    for i, obs in enumerate(data.observations):
        if obs.confidence < config.min_confidence:
            continue
        points = (obs.points - translation) @ rotation
        for j, ref in enumerate(data.references):
            if ref.semantic_class is not None and obs.semantic_class is not None and ref.semantic_class != obs.semantic_class:
                continue
            dim = dimension_cost(ref.prism, prisms[i])
            if dim > 0.5:
                continue
            distances = trees[j].query(points)[0]
            residual = float(np.median(distances))
            inliers = float(np.mean(distances <= config.distance_threshold))
            cost = residual / config.distance_threshold + dim + (1 - inliers) * 0.5
            costs[i, j] = cost
            details[i, j] = (residual, inliers, dim)
    rows, cols = linear_sum_assignment(costs)
    matches = [(i, j, float(costs[i, j])) for i, j in zip(rows, cols)
               if j < m and costs[i, j] < config.unmatched_cost and (i, j) in details]
    score = sum(c for _, _, c in matches) + config.unmatched_cost * (n - len(matches))
    return matches, score, details


def _refine(data, trees, pose, matches, config):
    best = pose.copy()
    history = []
    for _ in range(config.max_iterations):
        source, target, weights = [], [], []
        rotation, translation = pose[:3, :3], pose[:3, 3]
        for i, j, _ in matches:
            obs = data.observations[i].points
            local = (obs - translation) @ rotation
            distances, indices = trees[j].query(local)
            cutoff = min(config.distance_threshold * 2, float(np.quantile(distances, config.trim_fraction)))
            keep = distances <= cutoff
            if np.count_nonzero(keep) < 3:
                continue
            source.append(data.references[j].surface_points[indices[keep]])
            target.append(obs[keep])
            weights.append(np.full(np.count_nonzero(keep), 1 / np.count_nonzero(keep)))
        if not source:
            break
        source, target, weights = np.concatenate(source), np.concatenate(target), np.concatenate(weights)
        error = float(np.average(np.linalg.norm(source @ rotation.T + translation - target, axis=1), weights=weights))
        if history and error > min(history) + 1e-10:
            break
        history.append(error)
        best = pose.copy()
        updated = _rigid(source, target, weights)
        if np.linalg.norm(updated - pose) < 1e-7:
            break
        pose = updated
    return best, history


def align(data: AlignmentInput, config: RegistrationConfig = RegistrationConfig()):
    """Estimate a pose and return diagnostics. No reference IDs are inferred from observation IDs."""
    started = time.perf_counter()
    prisms = tuple(o.prism for o in data.observations)
    trees = tuple(cKDTree(c.surface_points) for c in data.references)
    candidate_count = 0
    rejected = {"confidence": 0, "semantic": 0, "dimensions": 0}
    for obs, prism in zip(data.observations, prisms):
        for ref in data.references:
            if obs.confidence < config.min_confidence:
                rejected["confidence"] += 1
            elif ref.semantic_class is not None and obs.semantic_class is not None and ref.semantic_class != obs.semantic_class:
                rejected["semantic"] += 1
            elif dimension_cost(ref.prism, prism) > 0.5:
                rejected["dimensions"] += 1
            else:
                candidate_count += 1
    hypotheses = []
    if data.initial_transform is not None:
        hypotheses.append(data.initial_transform.matrix.copy())
    for i, obs in enumerate(data.observations):
        if obs.confidence < config.min_confidence or len(obs.points) < 3:
            continue
        for ref in data.references:
            if ref.semantic_class is not None and obs.semantic_class is not None and ref.semantic_class != obs.semantic_class:
                continue
            if dimension_cost(ref.prism, prisms[i]) > 0.5:
                continue
            for permutation in signed_permutations():
                rotation = prisms[i].rotation @ permutation @ ref.prism.rotation.T
                pose = np.eye(4)
                pose[:3, :3] = rotation
                pose[:3, 3] = prisms[i].center - rotation @ ref.prism.center
                hypotheses.append(pose)
                if len(hypotheses) >= max(1, config.max_hypotheses * 3 // 4):
                    break
            if len(hypotheses) >= max(1, config.max_hypotheses * 3 // 4):
                break
        if len(hypotheses) >= max(1, config.max_hypotheses * 3 // 4):
            break
    # Structural center hypotheses are provisional. Partial surfaces may shift
    # their centers, so allow displacement up to the involved component sizes.
    structural_count = 0
    for obs_indices in combinations(range(len(data.observations)), 3):
        observed = np.array([prisms[i].center for i in obs_indices])
        if np.linalg.matrix_rank(observed - observed.mean(axis=0), tol=1e-7) < 2:
            continue
        for ref_indices in permutations(range(len(data.references)), 3):
            refs = [data.references[j] for j in ref_indices]
            if any((ref.semantic_class is not None and data.observations[i].semantic_class is not None
                    and ref.semantic_class != data.observations[i].semantic_class)
                   or dimension_cost(ref.prism, prisms[i]) > 0.5
                   for i, ref in zip(obs_indices, refs)):
                continue
            reference = np.array([ref.prism.center for ref in refs])
            if np.linalg.matrix_rank(reference - reference.mean(axis=0), tol=1e-7) < 2:
                continue
            tolerance = max(config.distance_threshold * 2,
                            0.5 * max(np.linalg.norm(ref.prism.dimensions) for ref in refs))
            if any(abs(np.linalg.norm(reference[a] - reference[b]) -
                       np.linalg.norm(observed[a] - observed[b])) > tolerance
                   for a, b in ((0, 1), (0, 2), (1, 2))):
                continue
            hypotheses.append(_rigid(reference, observed))
            structural_count += 1
            if len(hypotheses) >= config.max_hypotheses:
                break
        if len(hypotheses) >= config.max_hypotheses:
            break
    coarse_config = replace(config, distance_threshold=config.distance_threshold * config.coarse_distance_factor)
    scored = []
    for pose in hypotheses:
        matches, score, _ = _assignment(data, prisms, trees, pose, coarse_config)
        scored.append((score, -len(matches), pose, matches))
    scored.sort(key=lambda item: (item[0], item[1]))
    if not scored or len(scored[0][3]) < config.min_components:
        return {"status": "INSUFFICIENT_GEOMETRY", "reason": "fewer than the required geometrically consistent components",
                "transform": None, "candidate_count": candidate_count, "candidate_rejections": rejected,
                "hypothesis_count": len(hypotheses), "structural_hypothesis_count": structural_count,
                "best_coarse_match_count": 0 if not scored else len(scored[0][3]), "matches": [],
                "unmatched_observations": [o.component_id for o in data.observations],
                "unmatched_references": [r.component_id for r in data.references],
                "elapsed_seconds": time.perf_counter() - started}
    _, _, coarse, matches = scored[0]
    refined, history = _refine(data, trees, coarse, matches, coarse_config)
    refined_matches, refined_score, details = _assignment(data, prisms, trees, refined, config)
    coarse_matches, coarse_score, _ = _assignment(data, prisms, trees, coarse, config)
    if refined_score > coarse_score:
        refined, refined_matches = coarse, coarse_matches
        _, _, details = _assignment(data, prisms, trees, refined, config)
    if len(refined_matches) < config.min_components:
        return {"status": "INSUFFICIENT_GEOMETRY", "reason": "refined pose lacks the required final-threshold matches",
                "transform": None, "candidate_count": candidate_count, "candidate_rejections": rejected,
                "hypothesis_count": len(hypotheses), "structural_hypothesis_count": structural_count,
                "best_coarse_match_count": len(matches), "matches": [],
                "unmatched_observations": [o.component_id for o in data.observations],
                "unmatched_references": [r.component_id for r in data.references],
                "elapsed_seconds": time.perf_counter() - started}
    centers = np.array([data.references[j].prism.center for _, j, _ in refined_matches])
    rank = int(np.linalg.matrix_rank(centers - centers.mean(axis=0), tol=1e-7))
    equivalent = any(abs(item[0] - scored[0][0]) < 0.02 and
                     np.linalg.norm(item[2] - coarse) > 0.1 for item in scored[1:])
    status = "AMBIGUOUS" if rank < 2 or equivalent else "LOW_CONFIDENCE"
    transform = RigidTransform(data.references[0].prism.frame, data.observation_frame, refined)
    records = []
    for i, j, cost in refined_matches:
        obs, ref = data.observations[i], data.references[j]
        transformed = transform.apply(ref.surface_points)
        distances = cKDTree(transformed).query(obs.points)[0]
        reverse = cKDTree(obs.points).query(transformed)[0]
        records.append({"observation_id": obs.component_id, "cad_component_id": ref.component_id,
                        "cost": cost, "median": float(np.median(distances)),
                        "rmse": float(np.sqrt(np.mean(distances ** 2))),
                        "p95": float(np.percentile(distances, 95)),
                        "observation_inlier_ratio": float(np.mean(distances <= config.distance_threshold)),
                        "reference_coverage": float(np.mean(reverse <= config.distance_threshold)),
                        "aligned_prism": ref.prism.transformed(transform),
                        "aligned_vertices": transform.apply(ref.vertices), "reference": ref, "observation": obs})
    return {"status": status, "reason": ("pose hypotheses or component centers are ambiguous" if status == "AMBIGUOUS"
                       else "pose verification has not yet passed the Phase 4 acceptance gates"),
            "transform": transform, "inverse": transform.inverse(), "matches": records,
            "unmatched_observations": [o.component_id for i, o in enumerate(data.observations) if i not in {x[0] for x in refined_matches}],
            "unmatched_references": [r.component_id for j, r in enumerate(data.references) if j not in {x[1] for x in refined_matches}],
            "candidate_count": candidate_count, "candidate_rejections": rejected,
                "hypothesis_count": len(hypotheses), "structural_hypothesis_count": structural_count, "best_coarse_match_count": len(matches), "center_rank": rank, "residual_history": history,
            "confidence": float(np.mean([r["observation_inlier_ratio"] for r in records])) * (0.5 if status == "AMBIGUOUS" else 1),
            "elapsed_seconds": time.perf_counter() - started}
