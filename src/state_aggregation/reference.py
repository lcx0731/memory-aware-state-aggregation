"""Independent hidden-path and set-partition enumeration for tiny problems."""

from fractions import Fraction as F
from itertools import product

from .core import distribution, partition


def hidden_path_law(chain, blocks, initial, length, *, max_paths=200_000):
    blocks = partition(blocks, chain.n)
    initial = distribution(initial, chain.n)
    if type(length) is not int or not 1 <= length <= 12:
        raise ValueError("reference length must be in 1..12")
    if type(max_paths) is not int or not 1 <= max_paths <= 1_000_000:
        raise ValueError("invalid hidden path limit")
    if chain.n ** length > max_paths:
        raise ValueError("hidden path enumeration limit exceeded")
    labels = {i: b for b, block in enumerate(blocks) for i in block}
    law = {word: F(0) for word in product(range(len(blocks)), repeat=length)}
    for path in product(range(chain.n), repeat=length):
        probability = initial[path[0]]
        for left, right in zip(path, path[1:]):
            probability *= chain.rows[left][right]
        word = tuple(labels[i] for i in path)
        law[word] += probability
    return law


def set_partitions(n):
    """Enumerate every canonical set partition once, using restricted growth."""
    if type(n) is not int or not 1 <= n <= 6:
        raise ValueError("partition reference supports 1..6 states")

    def extend(labels):
        if len(labels) == n:
            yield tuple(tuple(i for i, b in enumerate(labels) if b == j)
                        for j in range(max(labels) + 1))
            return
        for label in range(max(labels) + 2):
            yield from extend(labels + (label,))

    yield from extend((0,))


def is_refinement(finer, coarser):
    return all(any(set(a) <= set(b) for b in coarser) for a in finer)


def reference_refinement(chain, initial):
    """Check all set partitions, not the production refinement signatures."""
    initial = partition(initial, chain.n)
    stable = []
    checked = 0
    for candidate in set_partitions(chain.n):
        checked += 1
        if not is_refinement(candidate, initial):
            continue
        valid = True
        for source in candidate:
            for i in source:
                for j in source:
                    for target in candidate:
                        left = sum(chain.rows[i][t] for t in target)
                        right = sum(chain.rows[j][t] for t in target)
                        if left != right:
                            valid = False
        if valid:
            stable.append(candidate)
    coarsest = [p for p in stable if all(is_refinement(other, p) for other in stable)]
    if len(coarsest) != 1:
        raise AssertionError("expected a unique coarsest stable refinement")
    return coarsest[0], checked
