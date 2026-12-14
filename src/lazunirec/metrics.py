"""Binary AUC with tied scores and impression-weighted user GAUC."""

from collections import defaultdict
from itertools import groupby


def auc(pairs):
    negatives, positives, wins = 0, 0, 0.0
    for _, group in groupby(sorted(pairs), key=lambda p: p[0]):
        labels = [label for _, label in group]
        pos = sum(labels)
        neg = len(labels) - pos
        wins += pos * (negatives + 0.5 * neg)
        negatives += neg
        positives += pos
    return wins / (positives * negatives) if positives and negatives else None


def binary_report(observations):
    groups = defaultdict(list)
    for user, score, label in observations:
        groups[user].append((score, label))
    weighted, count, eligible = 0.0, 0, 0
    for pairs in groups.values():
        value = auc(pairs)
        if value is not None:
            weighted += len(pairs) * value
            count += len(pairs)
            eligible += 1
    return {
        "observations": len(observations),
        "auc": auc([(score, label) for _, score, label in observations]),
        "gauc": weighted / count if count else None,
        "eligible_users": eligible,
    }
