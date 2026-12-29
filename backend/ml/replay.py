"""Evaluate the live decision policy on held-out scores, in recording order."""


def replay(rows, gru, forest):
    scores, warnings = [], []
    previous = since = None
    for row, short, context in zip(rows, gru, forest, strict=True):
        t = row["t"]
        if previous is None or row["name"] != previous["name"] or t - previous["t"] != 200:
            since = None
        previous = row
        sequence = row["x"]
        recent = sum(v[0] for v in sequence[-5:]) / 5
        score = max(short, context) if recent >= .6 and short >= .85 else context
        scores.append(score)
        if score < .55:
            since = None
        elif since is None:
            since = t
        supporting = sum(eyes >= .4 or pose >= .3 for eyes, _, pose in sequence)
        warnings.append(int(supporting >= 3 and since is not None and t - since >= 600))
    return scores, warnings
