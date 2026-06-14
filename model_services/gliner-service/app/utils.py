def normalize_entities(entities: list):
    """
    统一输出格式
    """
    result = []

    for e in entities:
        result.append({
            "text": e.get("text"),
            "label": e.get("label"),
            "start": e.get("start"),
            "end": e.get("end"),
            "score": float(e.get("score", 0.0))
        })

    return result
    