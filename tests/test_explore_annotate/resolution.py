"""Each fused belief's fate through habitat_embodied_sl/build_dataset.py's classified_map, for timeline.html and
resolution.html: merged into another belief during fusion, dropped or merged with adjacent parts by one of resolve's
steps (concept_graph.resolve_steps, replayed on the replay's beliefs, whose members are their detections), rejected as
background by keep_foreground, left without a class whose size fits it, or kept as a graph node."""
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

from common.utils.concept_graph import ConceptGraphObject, ResolveConfig, resolve_steps
from common.utils.image_memory import frames_showing
from common.utils.similarity_utils import overlap_ratio_matrix
from habitat_embodied_sl.build_dataset import ClassifiedMap
from timeline import FusionReplay

_MIN_SOURCE_OVERLAP = 0.5


def subscripted(base: str, number: int) -> str:
    return base + "".join("₀₁₂₃₄₅₆₇₈₉"[int(digit)] for digit in str(number))


def resolve_drops(
    beliefs: List[ConceptGraphObject], ids: List[int], config: ResolveConfig, voxel_size: float,
) -> Tuple[Dict[int, str], Dict[int, int], List[ConceptGraphObject]]:
    """resolve_steps replayed on beliefs: ({belief id: the step that dropped it}, {belief id: its resolved object's
    index} of the others, the resolved objects); a belief is followed by one of its members, which every step keeps."""
    members, dropped = {belief_id: min(belief.detected_frames) for belief_id, belief in zip(ids, beliefs)}, {}
    for step, outputs in resolve_steps(beliefs, voxel_size, config):
        owner = {member: index for index, obj in enumerate(outputs) for member in obj.detected_frames}
        dropped.update({belief_id: step for belief_id, member in members.items() if member not in owner and belief_id not in dropped})
    return dropped, {belief_id: owner[member] for belief_id, member in members.items() if member in owner}, outputs


def drop_text(step: str, belief: ConceptGraphObject, config: ResolveConfig) -> str:
    if step == "min_detections":
        return f"resolve: |S| = {belief.object_num_dets} < {config.obj_min_detections} detections"
    return f"resolve: under {config.min_points_threshold} points once {'denoised' if step == 'shared_points' else 'shared points were voted'}"


def source_indices(objects: List[ConceptGraphObject], sources: List[ConceptGraphObject], voxel_size: float) -> List[Optional[int]]:
    """Each of objects' classified-map source (cmap.sources' index) most of its points lie on, at least
    _MIN_SOURCE_OVERLAP of them, None if none: resolve replayed on the beliefs gives the build's objects."""
    overlap = overlap_ratio_matrix([obj.points for obj in objects], [source.points for source in sources], voxel_size)
    return [int(row.argmax()) if row.max() >= _MIN_SOURCE_OVERLAP else None for row in overlap]


def source_fate(source: Optional[int], cmap: ClassifiedMap, nodes: Dict[int, dict], min_detection_rate: float) -> dict:
    """What became of a resolved object, source its cmap.sources index: kept as a graph node, rejected as background
    (keep_foreground) or left without a class whose size fits it."""
    if source in nodes:
        node = nodes[source]
        return {"stage": "kept", "node": source, "text": f"kept as {subscripted('ω', source)}: {node['class']} ({node['oracle']['error']})"}
    if source is None:
        return {"stage": "unmatched", "node": None, "text": "its resolved object matches none of the build's"}
    visible = set(frames_showing(cmap.raytraced, source))
    if not visible:
        return {"stage": "background", "node": None, "text": "background: never raytraced visible"}
    rate = len(cmap.sources[source].detected_frames & visible) / len(visible)
    if rate < min_detection_rate:
        return {"stage": "background", "node": None, "text": f"background: detection rate r = {rate:.2f} < {min_detection_rate} ({len(visible)} frames show it)"}
    return {"stage": "no_class", "node": None, "text": "no class whose size range fits it"}


def final_fates(replay: FusionReplay, cmap: ClassifiedMap, nodes: Dict[int, dict], config: ResolveConfig, voxel_size: float) -> Dict[int, dict]:
    """{belief id: its fate} of the beliefs left after fusion, those merged as adjacent parts listing each other."""
    dropped, positions, outputs = resolve_drops(replay.objects, replay.ids, config, voxel_size)
    beliefs = dict(zip(replay.ids, replay.objects))
    fates = {belief_id: {"stage": step, "node": None, "text": drop_text(step, beliefs[belief_id], config)} for belief_id, step in dropped.items()}
    sources, parts = source_indices(outputs, cmap.sources, voxel_size), defaultdict(list)
    for belief_id, position in positions.items():
        parts[position].append(belief_id)
    for belief_id, position in positions.items():
        fate = source_fate(sources[position], cmap, nodes, config.min_detection_rate)
        fates[belief_id] = {**fate, "adjacent_parts": [other for other in parts[position] if other != belief_id]}
    return fates


def belief_fates(
    replay: FusionReplay, steps: List[dict], cmap: ClassifiedMap, nodes: Dict[int, dict], config: ResolveConfig, voxel_size: float,
) -> Dict[int, dict]:
    """{belief id, merged ones too: its fate}: a belief merged during fusion takes the fate of the one it ended in, with
    which one and at which step."""
    final, owners = final_fates(replay, cmap, nodes, config, voxel_size), replay.owners()
    merged_at = {merge["from"]: step["step"] for step in steps for merge in step["merges"]}
    return {
        belief_id: final[owners[member]] if owners[member] == belief_id
        else {**final[owners[member]], "fused_into": owners[member], "fused_at": merged_at.get(belief_id)}
        for belief_id, member in replay.first_members.items()
    }
