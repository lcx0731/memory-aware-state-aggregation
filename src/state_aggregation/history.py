"""Exact observed-history filtering; probability zero is not a conditional law."""

from dataclasses import dataclass
from fractions import Fraction as F
from itertools import product

from .core import distribution, partition


@dataclass(frozen=True)
class HistoryResult:
    probability: F
    posterior: tuple[F, ...] | None
    next_blocks: tuple[F, ...] | None


def history_forecast(chain, blocks, initial, history):
    blocks = partition(blocks, chain.n)
    initial = distribution(initial, chain.n)
    if not isinstance(history, (tuple, list)) or not 1 <= len(history) <= 64:
        raise ValueError("history must contain 1..64 block IDs")
    if any(type(b) is not int or not 0 <= b < len(blocks) for b in history):
        raise ValueError("invalid canonical block ID")
    # The first symbol observes X_0. Transition first only for later symbols.
    weights = tuple(initial[i] if i in blocks[history[0]] else F(0) for i in range(chain.n))
    for observed in history[1:]:
        weights = tuple(sum((weights[i] * chain.rows[i][j] for i in range(chain.n)), F(0))
                        if j in blocks[observed] else F(0) for j in range(chain.n))
    mass = sum(weights, F(0))
    if not mass:
        return HistoryResult(F(0), None, None)
    posterior = tuple(w / mass for w in weights)
    forecast = tuple(sum((posterior[i] * chain.rows[i][j]
                          for i in range(chain.n) for j in b), F(0)) for b in blocks)
    return HistoryResult(mass, posterior, forecast)


def path_law(chain, blocks, initial, length, *, max_words=100_000):
    """Distribution of observed words of a given number of symbols, including X_0."""
    blocks = partition(blocks, chain.n)
    initial = distribution(initial, chain.n)
    if type(length) is not int or not 1 <= length <= 64:
        raise ValueError("length must be a Python integer in 1..64")
    if type(max_words) is not int or not 1 <= max_words <= 1_000_000:
        raise ValueError("invalid word limit")
    if len(blocks) ** length > max_words:
        raise ValueError("observed word limit exceeded")
    return {word: history_forecast(chain, blocks, initial, word).probability
            for word in product(range(len(blocks)), repeat=length)}


def total_variation(left, right):
    """Exact distance for two valid finite distributions on word keys."""
    for law in (left, right):
        if any(type(v) is not F or v < 0 for v in law.values()) or sum(law.values()) != 1:
            raise ValueError("laws must contain nonnegative Fractions summing to 1")
    return sum((abs(left.get(k, F(0)) - right.get(k, F(0)))
                for k in left.keys() | right.keys()), F(0)) / 2
