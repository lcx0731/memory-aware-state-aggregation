"""Exact finite Markov chains, strong lumpability, and compatible refinement."""

from dataclasses import dataclass
from fractions import Fraction as F
import re


def exact(value):
    """Parse bounded exact inputs; never silently approximate binary floats."""
    if type(value) not in (int, str, F):
        raise ValueError("use an int, Fraction, or exact decimal/fraction string")
    if type(value) is str:
        if len(value) > 128 or not re.fullmatch(r"[+-]?\d+(?:/\d+|\.\d+)?", value):
            raise ValueError("invalid exact rational string")
    try:
        result = F(value)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("invalid exact rational") from exc
    if max(abs(result.numerator).bit_length(), result.denominator.bit_length()) > 512:
        raise ValueError("input integers must fit in 512 bits")
    return result


def distribution(values, n):
    if not isinstance(values, (tuple, list)) or len(values) != n:
        raise ValueError("distribution has the wrong shape")
    values = tuple(exact(x) for x in values)
    if any(x < 0 for x in values) or sum(values) != 1:
        raise ValueError("probabilities must be nonnegative and sum exactly to 1")
    return values


@dataclass(frozen=True, init=False)
class Chain:
    rows: tuple[tuple[F, ...], ...]

    def __init__(self, rows):
        if not isinstance(rows, (tuple, list)) or not 1 <= len(rows) <= 12:
            raise ValueError("provide a square transition matrix of size 1..12")
        object.__setattr__(self, "rows", tuple(distribution(row, len(rows)) for row in rows))

    @property
    def n(self):
        return len(self.rows)


def partition(blocks, n):
    """Canonicalize unordered blocks; block IDs follow ascending minimum state."""
    if not isinstance(blocks, (tuple, list)) or not 1 <= len(blocks) <= n:
        raise ValueError("provide a nonempty partition")
    parsed = []
    for block in blocks:
        if not isinstance(block, (tuple, list)) or not 1 <= len(block) <= n:
            raise ValueError("partition blocks must be nonempty lists or tuples")
        if any(type(i) is not int or not 0 <= i < n for i in block):
            raise ValueError("state indices must be Python integers in range")
        parsed.append(tuple(sorted(block)))
    flat = [i for b in parsed for i in b]
    if sorted(flat) != list(range(n)):
        raise ValueError("blocks must cover every state exactly once")
    return tuple(sorted(parsed))


def block_rows(chain, blocks):
    return tuple(tuple(sum((chain.rows[i][j] for j in b), F(0)) for b in blocks)
                 for i in range(chain.n))


@dataclass(frozen=True)
class Witness:
    left_state: int
    right_state: int
    left_block_probabilities: tuple[F, ...]
    right_block_probabilities: tuple[F, ...]


@dataclass(frozen=True)
class Audit:
    partition: tuple[tuple[int, ...], ...]
    strongly_lumpable: bool
    max_row_tv: F
    witness: Witness | None
    quotient: tuple[tuple[F, ...], ...] | None


def audit(chain, blocks):
    blocks = partition(blocks, chain.n)
    rows = block_rows(chain, blocks)
    defect, witness = F(0), None
    for block in blocks:
        for pos, i in enumerate(block):
            for j in block[pos + 1:]:
                tv = sum((abs(a - b) for a, b in zip(rows[i], rows[j])), F(0)) / 2
                if tv > defect:
                    defect = tv
                    witness = Witness(i, j, rows[i], rows[j])
    quotient = tuple(rows[b[0]] for b in blocks) if defect == 0 else None
    return Audit(blocks, defect == 0, defect, witness, quotient)


@dataclass(frozen=True)
class Refinement:
    partition: tuple[tuple[int, ...], ...]
    history: tuple[tuple[tuple[int, ...], ...], ...]
    quotient: tuple[tuple[F, ...], ...]


def refine(chain, blocks):
    """Coarsest strongly lumpable refinement respecting the given partition.

    The initial partition is a required observational constraint. Blocks are
    only split; merging all states would otherwise be a trivial solution.
    """
    current = partition(blocks, chain.n)
    history = [current]
    while True:
        signatures = block_rows(chain, current)
        split = []
        for block in current:
            buckets = {}
            for i in block:
                buckets.setdefault(signatures[i], []).append(i)
            split.extend(tuple(bucket) for bucket in buckets.values())
        updated = tuple(sorted(split))
        if updated == current:
            quotient = tuple(signatures[b[0]] for b in current)
            return Refinement(current, tuple(history), quotient)
        current = updated
        history.append(current)


def stationary(chain):
    """Solve pi P = pi, sum(pi)=1 exactly; reject nonunique stationary laws."""
    n = chain.n
    rows = [[chain.rows[i][j] - int(i == j) for i in range(n)] + [F(0)]
            for j in range(n - 1)]
    rows.append([F(1)] * n + [F(1)])
    for col in range(n):
        pivot = next((i for i in range(col, n) if rows[i][col]), None)
        if pivot is None:
            raise ValueError("stationary distribution is not unique")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        divisor = rows[col][col]
        rows[col] = [v / divisor for v in rows[col]]
        for i in range(n):
            if i != col:
                factor = rows[i][col]
                rows[i] = [a - factor * b for a, b in zip(rows[i], rows[col])]
    pi = tuple(row[-1] for row in rows)
    if min(pi) < 0 or sum(pi) != 1:
        raise ArithmeticError("invalid stationary solution")
    if any(sum(pi[i] * chain.rows[i][j] for i in range(n)) != pi[j] for j in range(n)):
        raise ArithmeticError("stationary equations failed")
    return pi


@dataclass(frozen=True)
class Projection:
    stationary: tuple[F, ...]
    block_stationary: tuple[F, ...]
    rows: tuple[tuple[F, ...], ...]


def stationary_projection(chain, blocks):
    """Stationary one-step conditional kernel; NOT a lumpability certificate."""
    blocks = partition(blocks, chain.n)
    pi = stationary(chain)
    masses = tuple(sum((pi[i] for i in b), F(0)) for b in blocks)
    if min(masses) == 0:
        raise ValueError("a block has zero stationary mass; its conditional row is undefined")
    rows = tuple(tuple(sum((pi[i] * chain.rows[i][j] for i in a for j in b), F(0)) / mass
                       for b in blocks) for a, mass in zip(blocks, masses))
    return Projection(pi, masses, rows)
