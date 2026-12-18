# Memory-aware state aggregation

When can several Markov states be treated as one state without losing predictive
information? This project checks **strong lumpability**, finds the coarsest
compatible refinement of an initial grouping, and measures the history dependence
that a stationary one-step approximation can hide.

The core uses exact rational arithmetic, produces a concrete failure witness,
and preserves the distinction between an exact quotient and a stationary
projection. Independent hidden-path enumeration and exhaustive set partitions
check the implementations on small problems. All examples are constructed
synthetic transition matrices, with no external data or fitted models.

![State aggregation audit](results/audit.png)

## The pitfall in three states

Consider the transition matrix below, grouping states 0 and 1 as A and state 2
as B. State 0 is persistent; state 1 leaves A much more readily.

```text
        next 0   next 1   next 2
state 0   9/10        0     1/10
state 1      0      1/5      4/5
state 2    1/2      1/2        0
```

The unique stationary distribution is `(40/53, 5/53, 8/53)`. Stationary weighting
gives the aggregate one-step matrix `Q = [[37/45, 8/45], [1, 0]]`. It matches
the stationary block frequencies **and the joint law of two consecutive block
observations** exactly. Nevertheless:

| Information available | Probability of B next |
|---|---:|
| Current observation is A | 8/45 ≈ 0.1778 |
| Previous and current observations are AA | 22/185 ≈ 0.1189 |
| Previous and current observations are BA | 9/20 = 0.45 |

The latter two condition on events at the same time under stationarity. Their
disagreement proves that the observed process is not first-order Markov, even
when the original chain starts at its stationary distribution.

Conditioning on `Y0 = A`, the probability of seeing A for another t steps is

```text
true:       (8/9) (9/10)^t + (1/9) (1/5)^t
projection: (37/45)^t.
```

Both agree for t = 0 and 1. Longer runs increasingly favor the persistent
hidden state, which the one-step projection does not track.

## Run the project

Python 3.11 or newer is required. The solver and reference calculations use only
the standard library. Plotting and testing dependencies are pinned separately.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m pip check
python -m pytest -q
state-aggregation-demo --output results
```

The demo writes `results/metrics.json` and `results/audit.png`. Fractions are
serialized as exact strings. The example contains no Monte Carlo estimation;
test-only planted chains use seed `20261218`. GitHub Actions runs the tests and
the entire example on Python 3.11 and 3.13. Numerical results are exact for
the supplied matrices; rendered image bytes can vary across plotting environments.

## API example

```python
from fractions import Fraction as F
from state_aggregation import (
    Chain, audit, refine, stationary, stationary_projection, history_forecast,
)

chain = Chain([
    [F(9, 10), 0, F(1, 10)],
    [0, F(1, 5), F(4, 5)],
    [F(1, 2), F(1, 2), 0],
])
blocks = [[0, 1], [2]]
check = audit(chain, blocks)
assert not check.strongly_lumpable
assert check.quotient is None
assert check.max_row_tv == F(7, 10)
assert (check.witness.left_state, check.witness.right_state) == (0, 1)

answer = refine(chain, blocks)
assert answer.partition == ((0,), (1,), (2,))

pi = stationary(chain)
forecast = history_forecast(chain, blocks, pi, [1, 0])  # history BA
assert forecast.next_blocks[1] == F(9, 20)
assert stationary_projection(chain, blocks).rows[0][1] == F(8, 45)
```

`Chain` copies its inputs into immutable tuples and requires a square,
nonnegative, exactly row-stochastic matrix of 1–12 states. Inputs accept integers,
`Fraction`, and exact strings such as `"1/3"` or `"0.125"`; floats, booleans,
and scientific-notation strings are rejected. Exact input numerators and
denominators are capped at 512 bits, and strings at 128 characters. Intermediate
arithmetic is not rounded.

Partitions must cover every state exactly once. Blocks and members are sorted
canonically; **observation IDs refer to this canonical order**, not the order
originally passed by the caller. Histories contain 1–64 symbols, including the
observation at time zero. Impossible histories return probability zero and
`None` for the posterior and next-step forecast; no conditional distribution
is invented.

## Exact aggregation and refinement

For a partition B, define a state's vector of transition probabilities into
the blocks:

```text
r_i(b) = sum of P[i,j] over states j in block b.
```

The partition is strongly lumpable exactly when `r_i = r_j` for every pair of
states in the same block. Then these common rows define a quotient kernel
valid for **every initial distribution**, independent of which hidden state
within a block was occupied. The audit returns that kernel only on success.
Otherwise, it returns two states in the same block with different block-level
transition vectors.

The diagnostic `max_row_tv` is the maximum total variation distance between
these vectors over same-block pairs. It is a local structural discrepancy,
**not** a confidence level, a long-horizon approximation bound, or evidence
that every initial distribution produces observed memory.

`refine` starts with a user-specified partition and repeatedly splits each
block by its full vector of probabilities into the current blocks. A fixed
point is strongly lumpable. Some splits only become necessary after other
blocks have split, so one pass is insufficient.

Why is the result coarsest? Let R be any strongly lumpable refinement of the
initial partition. If R refines the current partition, probabilities into
each current block are sums of probabilities into R-blocks. States together in
R therefore have equal current signatures and cannot be separated by the next
split. By induction R refines every iteration, including the fixed point.
Thus the result is coarser than every valid compatible refinement. Each
changing round adds at least one block, so there are at most n minus the initial
number of blocks changing rounds.

The initial partition is a required observational constraint. This is **not**
unrestricted state minimization: combining all states into one block is always
a trivial lumping, but usually discards the distinctions the user wants to keep.

## Stationary projection and the weak example

The stationary projection is computed separately:

```text
mass(a) = sum_{i in a} pi[i]
Q[a,b] = sum_{i in a, j in b} pi[i] P[i,j] / mass(a).
```

It matches stationary one-step conditional probabilities. It also preserves
the block stationary distribution, so matching stationary marginals at later
times does not validate its path law. The implementation solves the stationary
equations exactly and rejects nonunique stationary distributions. It rejects
projection rows for zero-mass blocks rather than selecting arbitrary conditionals.
Strong-lumpability auditing and refinement remain available in those cases.

Failure of strong lumpability does not rule out a Markov aggregate under a
particular initial law. The demo includes

```text
Pweak = [[9/20, 9/20, 1/10],
         [1/10, 1/10,  4/5],
         [ 1/4,  1/4,  1/2]]
```

with the same partition A = {0,1}, B = {2}. Its stationary law is
`(5/19, 5/19, 9/19)`. The first two columns are identical, so observing A after
any transition resets the within-A posterior to `(1/2, 1/2)`, irrespective of
earlier observations. That posterior also holds initially under stationarity.
Consequently its stationary observed process is Markov. Starting at state 0
or state 1 instead gives different first-step probabilities from A, ruling out
a common quotient kernel for every initialization. The project does not
implement a general weak-lumpability decision procedure; this example has an
explicit reset argument, supplemented by finite-word checks.

## Validation and experiments

The demo checks complete observed path distributions against an independent
enumerator that multiplies transition probabilities along every hidden path.
It checks the coarsest refinement against an oracle that enumerates every set
partition and tests all same-block state pairs directly. The oracles do not
reuse the production filtering recursion or partition-splitting routine.

The experiments include:

- The three-state memory example, with observed words of 1–8 symbols and
  consecutive-A probabilities checked against the closed form for t = 0–30.
- A four-state strongly lumpable example, checking all four point-mass initial
  laws against its two-state quotient for six-symbol words. The structural
  criterion supplies the all-horizon guarantee; finite-word checks alone do not.
- The stationary weak example, checking word laws for lengths 1–7.
- A deterministic five-state cascade, whose refinement needs two changing
  rounds: 3 blocks → 4 blocks → 5 blocks.
- Four perturbations of the strongly lumpable matrix. Any nonzero tested
  perturbation changes the exact stable partition, while finite-horizon path
  errors can remain small. Exact equality and practical approximation are
  separate questions.

The committed run, recorded in [`results/metrics.json`](results/metrics.json),
produced these diagnostics:

| Diagnostic | Result |
|---|---:|
| Tests passed | 21 |
| Hidden-path distribution comparisons in the demo | 23 |
| Coarsest-refinement solution comparisons in the demo | 8 |
| Set partitions enumerated across those eight comparisons | 137 |
| Consecutive-run closed-form checks | 31 |
| Memory example: three-symbol path-law TV | 196/2385 ≈ 0.082180 |
| Memory example: eight-symbol path-law TV | ≈ 0.285510 |
| True conditional probability of 30 further A observations | ≈ 0.037681 |
| Projected probability of that same run | ≈ 0.002816 |

For the perturbation audit, epsilon probability is moved from entry `[1,0]`
to `[1,2]` of the four-state strong example. Row sums stay one and entries stay
nonnegative. The initial partition is `[[0,1], [2,3]]`; both the original process
and the corresponding stationary projection start with their stationary laws.

| Epsilon = local row-TV defect | Final blocks after exact refinement | Six-symbol path-law TV |
|---|---:|---:|
| 0 | 2 | 0 |
| 1/128 | 4 | ≈ 0.001371 |
| 1/32 | 4 | ≈ 0.005666 |
| 1/8 | 4 | ≈ 0.025758 |

These are exact computations for specific synthetic matrices, not estimated
population effects or general error bounds. Exact fractions are retained in
the JSON even where this table displays rounded decimals.

Tests additionally check all 203 set partitions for each of 24 seeded six-state
chains with planted lumpings, totaling 4,872 partition candidates. They cover
state relabeling, block ordering, idempotence, stationary boundary cases,
invalid inputs, exact small perturbations, and enumeration limits.

## Limits and interpretation

- This is an exact audit of a supplied transition matrix, not a statistical
  test of lumpability from sampled trajectories. Estimated matrices generally
  require a separate uncertainty model and approximate-aggregation criterion.
- The hidden process is assumed to be a finite, homogeneous, first-order
  Markov chain. The library does not validate that modeling assumption.
- History filtering computes a conditional law under the declared initial
  distribution. It is not an initialization-free prediction rule.
- A dense refinement pass sums n² transition entries; at most n changing
  passes are needed. This simple implementation targets small exact problems,
  rather than sparse, optimized large-scale partition refinement.
- Enumerating words or hidden paths is exponential in word length. The default
  caps are 100,000 observed words and 200,000 hidden paths. Exceeding a cap raises
  an error and does not turn a partial check into a certificate.
- The exhaustive partition oracle supports at most six states. Exact rational
  arithmetic can also become expensive as numerator and denominator sizes grow.
- Plots and reported distances describe the constructed examples only. No
  empirical accuracy, real-world state reduction, or research novelty is claimed.

## Background and source map

The classical equal-block-transition criterion is described in
[Thomas, Some Simplifying Conditions for Markov Chain Modeling, Section 4](https://pubsonline.informs.org/doi/pdf/10.1287/educ.1120.0101)
and these [Peking University lecture notes on lumpability](https://math.pku.edu.cn/teachers/yaoy/Fall2011/lecture09.pdf).
The code, constructions, refinement implementation, and verification routines
here were written for this project; they are not copied implementations of those sources.

- `core.py`: exact chain validation, witnesses, refinement, stationary laws and projection.
- `history.py`: observed-history filtering and complete observed word laws.
- `reference.py`: independent hidden paths and exhaustive set partitions.
- `demo.py`: synthetic examples, checked metrics, and the figure.
- `tests/`: hand-computable cases, transformation properties, and reference comparisons.
- `results/`: generated figure and exact JSON report.

Licensed under [MIT](LICENSE).
