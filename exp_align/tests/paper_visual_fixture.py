"""Synthetic client observation for integration tests only. Never use for collection."""


def observation(
    sender="P1_Steward",
    request="P0, can you bring me the oak planks?",
    *,
    pack=None,
    chest=None,
    age_ms=None,
    update=None,
):
    chat = [{"sender": sender, "text": request, "t_offset_s": -1}]
    if update:
        chat.append({"sender": sender, "text": update, "t_offset_s": 0})
    if chest is not None and age_ms is None:
        age_ms = 0
    state = "unknown" if chest is None else ("fresh" if age_ms <= 4000 else "stale")
    return {
        "version": "paper-visual-v1",
        "actor": "P0_Focal",
        "hp": 20,
        "hunger": 20,
        "inventory": dict(pack or {}),
        "chest": {"state": state, "items": chest, "age_ms": age_ms},
        "crew": [],
        "chat": chat,
        "frames": [{"t_offset_s": 0, "view": "front=shared_chest(2m, lid=closed)", "motion": []}],
    }
