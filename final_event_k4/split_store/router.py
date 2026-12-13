"""Classify the truth relationship of two questions using text only."""
def classify(model, source, query, suffix):
    if source == query:
        return "same", []
    prompts = [
        "Consider these two yes/no questions about the same recording. "
        f"First question: {source}\nSecond question: {query}\n"
        + rule
        for rule in (
            "Would a truthful answer to the second question always be the same as the answer to the first?",
            "Would a truthful answer to the second question always be the opposite of the answer to the first?",
        )
    ]
    logits = model.read([None] * 4, [p + suffix[o] for p in prompts for o in (0, 1)])
    assert logits.isfinite().all()
    values = logits.tolist()
    same, opposite = [
        first[0] - first[1] + second[1] - second[0] > 0
        for first, second in (values[:2], values[2:])
    ]
    return ("same" if same and not opposite else "opposite" if opposite and not same else "audio"), values
