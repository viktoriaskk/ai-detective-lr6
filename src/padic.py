from itertools import groupby


def code(path):
    a0, a1, a2 = path
    return a0 + 3 * a1 + 9 * a2


def distance(left, right):
    for k, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return 3 ** -k
    return 0


def branches(claims):
    ordered = sorted(claims, key=lambda c: (c.path, c.event_time is None, c.event_time or "", c.claim_id))
    return [(path, list(group)) for path, group in groupby(ordered, key=lambda c: c.path)]
