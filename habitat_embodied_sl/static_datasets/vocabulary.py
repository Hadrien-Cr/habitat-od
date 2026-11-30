"""Vocabulary of a static test set (nyu_depth_v2.py, sunrgbd.py, and detection_sources.py's sources), counted on its
--max-images drawn images: its raw class names grouped by canonical spelling (lowercased, "_" and "-" read as spaces, a
trailing plural "s" dropped), each group named by its most frequent spelling and kept with at least --min-occurrences
objects: 1 for a set's vanilla test set (<set>_vanilla), every class; MIN_OCCURRENCES for its common_frequent one
(<set>_common_frequent), so classes with a handful of test objects don't dominate the mean AP."""
from collections import Counter, defaultdict
from typing import Iterable

MIN_OCCURRENCES = 11  # more than 10 objects, LVIS's rare/common boundary


def spelling(name: str) -> str:
    """name lowercased, "_" and "-" read as spaces."""
    return " ".join(name.lower().replace("_", " ").replace("-", " ").split())


def canonical(name: str) -> str:
    """spelling(name) without a trailing plural "s" (but "ss", e.g. glass)."""
    spelled = spelling(name)
    return spelled[:-1] if spelled.endswith("s") and not spelled.endswith("ss") else spelled


def frequent_classes(occurrences: Iterable[str], min_occurrences: int) -> dict:
    """{raw name: class} of occurrences' raw names (one per object) whose group has at least min_occurrences objects, a
    group's class its most frequent spelling."""
    raw_counts = Counter(occurrences)
    groups = defaultdict(Counter)
    for name, count in raw_counts.items():
        groups[canonical(name)][spelling(name)] += count
    classes = {key: group.most_common(1)[0][0] for key, group in groups.items() if sum(group.values()) >= min_occurrences}
    return {name: classes[canonical(name)] for name in raw_counts if canonical(name) in classes}
