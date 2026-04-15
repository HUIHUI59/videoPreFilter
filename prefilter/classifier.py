from __future__ import annotations

from typing import Dict, List, Tuple

from .config import ThresholdsConfig
from .types import MotionMetrics, PersonMetrics, QualityMetrics


def decide_scene_label(
    quality: QualityMetrics,
    person: PersonMetrics,
    motion: MotionMetrics,
    clip_scores: Dict[str, float],
    cfg: ThresholdsConfig,
) -> Tuple[str, float, List[str]]:
    reasons: List[str] = []
    if not quality.quality_ok:
        return "reject_quality", 0.99, quality.reject_reasons

    if person.person_related:
        reasons.append("person_present")
        if motion.motion_score >= cfg.action_motion_threshold:
            reasons.append("motion_high")
            return "person_action", 0.82, reasons
        reasons.append("motion_low")
        return "person_static", 0.80, reasons

    if clip_scores:
        scenery_score = max(
            clip_scores.get("a landscape shot", 0.0),
            clip_scores.get("a cityscape shot", 0.0),
            clip_scores.get("a nature scene", 0.0),
        )
        indoor_score = clip_scores.get("an empty indoor scene", 0.0)
        person_score = max(
            clip_scores.get("a close-up of a person", 0.0),
            clip_scores.get("people talking", 0.0),
            clip_scores.get("a person in motion", 0.0),
        )
        if scenery_score > max(indoor_score, person_score):
            return "scenery", min(0.80, 0.55 + scenery_score), ["no_person", "clip_scenery"]
        return "uncertain", 0.55, ["no_person", "clip_uncertain"]

    return "scenery", 0.65, ["no_person", "rule_based"]
