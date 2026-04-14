from __future__ import annotations

SEMANTIC_NAME_TO_ID = {
    "other": 0,
    "floor": 1,
    "ceiling": 2,
    "wall": 3,
    "opening": 4,
}

ID_TO_SEMANTIC_NAME = {value: key for key, value in SEMANTIC_NAME_TO_ID.items()}

SEMANTIC_COLORS = {
    SEMANTIC_NAME_TO_ID["other"]: (0.60, 0.60, 0.60),
    SEMANTIC_NAME_TO_ID["floor"]: (0.96, 0.68, 0.16),
    SEMANTIC_NAME_TO_ID["ceiling"]: (0.25, 0.55, 0.95),
    SEMANTIC_NAME_TO_ID["wall"]: (0.12, 0.72, 0.35),
    SEMANTIC_NAME_TO_ID["opening"]: (0.90, 0.20, 0.24),
}

DIRECTION_UNKNOWN = -1

DIRECTION_NAMES = {
    -1: "unknown",
    0: "+X",
    1: "+Y",
    2: "-X",
    3: "-Y",
}

DIRECTION_COLORS = {
    -1: (0.50, 0.50, 0.50),
    0: (0.89, 0.29, 0.20),
    1: (0.22, 0.49, 0.88),
    2: (0.95, 0.69, 0.21),
    3: (0.14, 0.67, 0.56),
}


def semantic_from_filename(stem: str) -> int:
    name = stem.lower()
    if name.startswith("wall"):
        return SEMANTIC_NAME_TO_ID["wall"]
    if name.startswith("floor"):
        return SEMANTIC_NAME_TO_ID["floor"]
    if name.startswith("ceiling"):
        return SEMANTIC_NAME_TO_ID["ceiling"]
    if name.startswith("door") or name.startswith("window") or name.startswith("opening"):
        return SEMANTIC_NAME_TO_ID["opening"]
    return SEMANTIC_NAME_TO_ID["other"]
