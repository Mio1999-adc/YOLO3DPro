"""Component-level fusion with explicit alignment and evidence provenance."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class BranchEstimate:
    sample_id: str
    component_id: str
    value: float | None
    valid: bool
    alignment_mode: str
    alignment_status: str
    frame: str
    unit: str = 'm'
    reliability: float | None = None
    bounds: tuple[float, float] | None = None
    provenance: str = 'inference'
    input_fingerprint: str | None = None

    def __post_init__(self):
        if not self.sample_id or not self.component_id or not self.frame:
            raise ValueError('sample, component and coordinate frame are required')
        if self.unit != 'm' or self.alignment_mode not in ('CONTROLLED_ORACLE', 'AUTONOMOUS_ESTIMATED'):
            raise ValueError('invalid unit or alignment mode')
        if (not isinstance(self.input_fingerprint, str) or len(self.input_fingerprint) != 64
                or any(character not in '0123456789abcdef' for character in self.input_fingerprint)):
            raise ValueError('valid aligned-scene SHA-256 fingerprint is required')
        if not isinstance(self.valid, bool):
            raise ValueError('branch validity must be boolean')
        if self.value is not None and (not math.isfinite(self.value) or not 0 <= self.value <= 1):
            raise ValueError('progress must be finite and in [0, 1]')
        if self.valid and self.value is None:
            raise ValueError('valid branch requires a point estimate')
        if self.reliability is not None and (not math.isfinite(self.reliability) or not 0 <= self.reliability <= 1):
            raise ValueError('heuristic reliability must be in [0, 1]')
        if self.bounds is not None:
            if len(self.bounds) != 2 or not all(math.isfinite(v) for v in self.bounds) or not 0 <= self.bounds[0] <= self.bounds[1] <= 1:
                raise ValueError('invalid completion bounds')


@dataclass(frozen=True)
class FusionConfig:
    method: str = 'fixed'
    alpha: float = .5
    allow_single_branch: bool = False
    max_disagreement: float | None = None

    def __post_init__(self):
        if self.method not in ('learned', 'analytical', 'fixed', 'confidence'):
            raise ValueError('unsupported fusion method')
        if not math.isfinite(self.alpha) or not 0 <= self.alpha <= 1:
            raise ValueError('alpha must be in [0, 1]')
        if self.max_disagreement is not None and (not math.isfinite(self.max_disagreement) or not 0 <= self.max_disagreement <= 1):
            raise ValueError('maximum disagreement must be in [0, 1]')


def fuse(learned: BranchEstimate, analytical: BranchEstimate, config: FusionConfig = FusionConfig()):
    """Return a fused result, abstaining for invalid evidence or alignment.

    Reliability values are heuristic inputs. Bounds remain separate and are not
    used to clamp the prediction. An interval without a point estimate is not a
    valid analytical branch.
    """
    identity = ('sample_id', 'component_id', 'alignment_mode', 'alignment_status', 'frame', 'unit', 'input_fingerprint')
    if any(getattr(learned, name) != getattr(analytical, name) for name in identity):
        raise ValueError('branch identity, alignment and frames must agree')
    alignment_accepted = (learned.alignment_mode == 'CONTROLLED_ORACLE' and learned.alignment_status == 'CONTROLLED_ALIGNMENT') or (
        learned.alignment_mode == 'AUTONOMOUS_ESTIMATED' and learned.alignment_status == 'SUCCESS')
    result = {'sample_id': learned.sample_id, 'component_id': learned.component_id, 'method': config.method,
              'alignment_mode': learned.alignment_mode, 'alignment_status': learned.alignment_status,
              'frame': learned.frame, 'unit': learned.unit, 'analytical_bounds': analytical.bounds,
              'learned_provenance': learned.provenance, 'analytical_provenance': analytical.provenance,
              'value': None, 'valid': False, 'status': 'UNAVAILABLE', 'reason': None, 'weights': None,
              'disagreement': None}
    if not alignment_accepted:
        result['reason'] = 'alignment is not accepted'
        return result
    availability = [learned.valid and learned.value is not None, analytical.valid and analytical.value is not None]
    if all(availability):
        result['disagreement'] = abs(learned.value - analytical.value)
    if config.method == 'learned':
        availability[1] = False
    elif config.method == 'analytical':
        availability[0] = False
    if not any(availability):
        result['reason'] = 'no valid branch estimate'
        return result
    if sum(availability) == 1:
        if config.method in ('fixed', 'confidence') and not config.allow_single_branch:
            result['reason'] = 'single-branch fallback disabled'
            return result
        chosen = learned if availability[0] else analytical
        result.update(value=chosen.value, valid=True, status='DEGRADED' if config.method in ('fixed', 'confidence') else 'VALID',
                      weights=[1.0, 0.0] if availability[0] else [0.0, 1.0])
        return result
    if config.max_disagreement is not None and result['disagreement'] > config.max_disagreement:
        result.update(status='AMBIGUOUS', reason='branch disagreement exceeds configured threshold')
        return result
    if config.method == 'fixed':
        weights = [config.alpha, 1 - config.alpha]
    else:
        if learned.reliability is None or analytical.reliability is None:
            result['reason'] = 'both heuristic reliability values are required'
            return result
        total = learned.reliability + analytical.reliability
        if total <= 0:
            result['reason'] = 'total reliability is zero'
            return result
        weights = [learned.reliability / total, analytical.reliability / total]
    result.update(value=weights[0] * learned.value + weights[1] * analytical.value,
                  valid=True, status='VALID', weights=weights)
    return result
