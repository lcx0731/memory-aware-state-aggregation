from fractions import Fraction as F
from itertools import product
import random

import pytest

from state_aggregation import (
    Chain, audit, partition, refine, stationary, stationary_projection,
    history_forecast, path_law, total_variation, hidden_path_law, reference_refinement,
)
from state_aggregation.reference import is_refinement, set_partitions


def memory_chain():
    return Chain([[F(9, 10), 0, F(1, 10)],
                  [0, F(1, 5), F(4, 5)], [F(1, 2), F(1, 2), 0]])


def good_chain(epsilon=F(0)):
    return Chain([[F(1, 2), F(1, 4), F(1, 8), F(1, 8)],
                  [F(1, 8) - epsilon, F(5, 8), F(1, 4) + epsilon, 0],
                  [F(1, 8), F(1, 8), F(1, 4), F(1, 2)],
                  [F(1, 4), 0, F(5, 8), F(1, 8)]])


def weak_chain():
    return Chain([[F(9, 20), F(9, 20), F(1, 10)],
                  [F(1, 10), F(1, 10), F(4, 5)],
                  [F(1, 4), F(1, 4), F(1, 2)]])


def test_hand_computable_failure_witness_and_stationary_projection():
    chain, blocks = memory_chain(), [[0, 1], [2]]
    result = audit(chain, blocks)
    assert not result.strongly_lumpable and result.quotient is None
    assert result.max_row_tv == F(7, 10)
    assert (result.witness.left_state, result.witness.right_state) == (0, 1)
    assert result.witness.left_block_probabilities == (F(9, 10), F(1, 10))
    assert result.witness.right_block_probabilities == (F(1, 5), F(4, 5))
    projected = stationary_projection(chain, blocks)
    assert projected.stationary == (F(40, 53), F(5, 53), F(8, 53))
    assert projected.block_stationary == (F(45, 53), F(8, 53))
    assert projected.rows == ((F(37, 45), F(8, 45)), (F(1), F(0)))


def test_history_changes_the_next_block_prediction_at_stationarity():
    chain, blocks = memory_chain(), [[0, 1], [2]]
    pi = stationary(chain)
    one = history_forecast(chain, blocks, pi, [0])
    aa = history_forecast(chain, blocks, pi, [0, 0])
    ba = history_forecast(chain, blocks, pi, [1, 0])
    assert one.next_blocks[1] == F(8, 45)
    assert aa.next_blocks[1] == F(22, 185)
    assert ba.next_blocks[1] == F(9, 20)
    assert aa.posterior == (F(36, 37), F(1, 37), F(0))
    assert one.probability == F(45, 53)


def test_zero_probability_history_has_no_invented_forecast():
    result = history_forecast(memory_chain(), [[0, 1], [2]], [0, 0, 1], [1, 1])
    assert result.probability == 0 and result.posterior is None and result.next_blocks is None


def test_observed_path_laws_match_independent_hidden_enumeration():
    chain, blocks = memory_chain(), [[0, 1], [2]]
    for initial in ([1, 0, 0], [0, 1, 0], stationary(chain)):
        for length in range(1, 6):
            law = path_law(chain, blocks, initial, length)
            assert law == hidden_path_law(chain, blocks, initial, length)
            assert sum(law.values()) == 1


def test_projection_matches_pairs_but_not_three_symbol_law():
    chain, blocks = memory_chain(), [[0, 1], [2]]
    projected = stationary_projection(chain, blocks)
    macro = Chain(projected.rows)
    for length in (1, 2):
        assert path_law(chain, blocks, projected.stationary, length) == path_law(
            macro, [[0], [1]], projected.block_stationary, length)
    distance = total_variation(path_law(chain, blocks, projected.stationary, 3),
                              path_law(macro, [[0], [1]], projected.block_stationary, 3))
    assert distance == F(196, 2385)


def test_lumpable_quotient_preserves_paths_for_every_point_mass_initialization():
    chain, blocks = good_chain(), [[0, 1], [2, 3]]
    result = audit(chain, blocks)
    assert result.strongly_lumpable and result.max_row_tv == 0 and result.witness is None
    assert result.quotient == ((F(3, 4), F(1, 4)), (F(1, 4), F(3, 4)))
    macro = Chain(result.quotient)
    for start in range(4):
        initial = [int(i == start) for i in range(4)]
        observed = path_law(chain, blocks, initial, 5)
        assert observed == hidden_path_law(chain, blocks, initial, 5)
        macro_initial = [int(start in b) for b in blocks]
        assert observed == path_law(macro, [[0], [1]], macro_initial, 5)


def test_stationary_weak_lumping_is_not_a_strong_certificate():
    chain, blocks = weak_chain(), [[0, 1], [2]]
    projected = stationary_projection(chain, blocks)
    assert projected.stationary == (F(5, 19), F(5, 19), F(9, 19))
    assert audit(chain, blocks).max_row_tv == F(7, 10)
    macro = Chain(projected.rows)
    assert path_law(chain, blocks, projected.stationary, 6) == path_law(
        macro, [[0], [1]], projected.block_stationary, 6)
    # Equal first two columns reset the A-posterior to (1/2,1/2).
    assert all(row[0] == row[1] for row in chain.rows)
    for word in product(range(2), repeat=3):
        result = history_forecast(chain, blocks, projected.stationary, word)
        assert result.next_blocks == projected.rows[word[-1]]
    assert history_forecast(chain, blocks, [1, 0, 0], [0]).next_blocks[1] == F(1, 10)
    assert history_forecast(chain, blocks, [0, 1, 0], [0]).next_blocks[1] == F(4, 5)


def test_refinement_requires_multiple_passes_and_preserves_initial_distinctions():
    chain = Chain([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1],
                   [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]])
    result = refine(chain, [[0, 1], [2, 3], [4]])
    assert result.history == (((0, 1), (2, 3), (4,)),
                              ((0, 1), (2,), (3,), (4,)),
                              ((0,), (1,), (2,), (3,), (4,)))
    reference, checked = reference_refinement(chain, [[0, 1], [2, 3], [4]])
    assert result.partition == reference and checked == 52
    assert refine(chain, [list(range(5))]).partition == ((0, 1, 2, 3, 4),)


def test_small_perturbation_is_not_rounded_into_an_exact_certificate():
    blocks = [[0, 1], [2, 3]]
    assert len(refine(good_chain(), blocks).partition) == 2
    for eps in [F(1, 2**100), F(1, 128), F(1, 8)]:
        chain = good_chain(eps)
        assert audit(chain, blocks).max_row_tv == eps
        assert len(refine(chain, blocks).partition) == 4


def test_reference_partition_enumerator_has_bell_counts_without_duplicates():
    for n, count in enumerate([1, 2, 5, 15, 52, 203], start=1):
        candidates = list(set_partitions(n))
        assert len(candidates) == len(set(candidates)) == count


def test_coarsest_refinement_against_all_partitions_on_seeded_planted_chains():
    rng = random.Random(20261218)
    planted = [[0, 1], [2, 3], [4, 5]]
    checked = 0
    for case in range(24):
        macro_weights = [[rng.randrange(1, 7) for _ in range(3)] for _ in range(3)]
        rows = []
        for i in range(6):
            weights = macro_weights[i // 2]
            row = []
            for w in weights:
                split = rng.randrange(1, 6)
                mass = F(w, sum(weights))
                row.extend([mass * F(split, 6), mass * F(6 - split, 6)])
            rows.append(row)
        chain = Chain(rows)
        assert audit(chain, planted).strongly_lumpable
        initial = [[0, 1, 2, 3], [4, 5]] if case % 2 == 0 else [[0, 2, 4], [1, 3, 5]]
        result = refine(chain, initial)
        reference, count = reference_refinement(chain, initial)
        assert result.partition == reference
        assert audit(chain, result.partition).strongly_lumpable
        assert all(is_refinement(b, a) for a, b in zip(result.history, result.history[1:]))
        assert refine(chain, result.partition).history == (result.partition,)
        checked += count
    assert checked == 4872


def test_state_permutation_equivariance_and_block_order_canonicalization():
    chain = good_chain(F(1, 128))
    blocks = [[0, 1], [2, 3]]
    original = refine(chain, blocks)
    permutation = [2, 0, 3, 1]  # new state -> old state
    inverse = {old: new for new, old in enumerate(permutation)}
    changed = Chain([[chain.rows[i][j] for j in permutation] for i in permutation])
    new_blocks = [[inverse[i] for i in b] for b in blocks]
    result = refine(changed, new_blocks)
    mapped_back = partition([[permutation[i] for i in b] for b in result.partition], 4)
    assert mapped_back == original.partition
    assert refine(chain, [[3, 2], [1, 0]]) == original


def test_stationary_unique_reducible_periodic_and_single_state_cases():
    assert stationary(Chain([[0, 1], [1, 0]])) == (F(1, 2), F(1, 2))
    assert stationary(Chain([[0, 1], [0, 1]])) == (F(0), F(1))
    assert stationary(Chain([[1]])) == (F(1),)
    with pytest.raises(ValueError, match='not unique'):
        stationary(Chain([[1, 0], [0, 1]]))
    with pytest.raises(ValueError, match='zero stationary mass'):
        stationary_projection(Chain([[0, 1], [0, 1]]), [[0], [1]])


@pytest.mark.parametrize('bad', [True, 0.5, float('nan'), '1/0', '1e1000000', F(1, 2**513)])
def test_inexact_or_unbounded_inputs_are_rejected(bad):
    with pytest.raises(ValueError):
        Chain([[bad]])


def test_invalid_shapes_probabilities_partitions_and_histories():
    for rows in [[], [[1, 0]], [[1, 0], [1, -1]], [[1, 0], [0, 2]]]:
        with pytest.raises(ValueError):
            Chain(rows)
    for blocks in [[], [[0], []], [[0], [0, 1, 2]], [[0, 1]], [[True, 0], [2]]]:
        with pytest.raises(ValueError):
            audit(memory_chain(), blocks)
    for history in [[], [True], [-1], [2], [0] * 65]:
        with pytest.raises(ValueError):
            history_forecast(memory_chain(), [[0, 1], [2]], [1, 0, 0], history)


def test_input_snapshot_enumeration_limits_and_tv_validation():
    rows = [[1, 0], [0, 1]]
    chain = Chain(rows)
    rows[0][0] = 0
    assert chain.rows[0][0] == 1
    with pytest.raises(ValueError, match='word limit'):
        path_law(chain, [[0], [1]], [1, 0], 20)
    with pytest.raises(ValueError, match='hidden path'):
        hidden_path_law(memory_chain(), [[0, 1], [2]], [1, 0, 0], 12)
    with pytest.raises(ValueError):
        total_variation({(0,): F(1, 2)}, {(0,): F(1)})
    assert total_variation({(0,): F(1)}, {(1,): F(1)}) == 1
