"""Constructed chains illustrating exact aggregation, memory, and initialization."""

import argparse
from dataclasses import asdict
from fractions import Fraction as F
import json
from pathlib import Path

from . import (
    Chain, audit, refine, stationary_projection, history_forecast,
    path_law, total_variation, hidden_path_law, reference_refinement,
)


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


def cascade_chain():
    return Chain([[0, 0, 1, 0, 0], [0, 0, 0, 1, 0], [0, 0, 0, 0, 1],
                  [0, 0, 0, 1, 0], [0, 0, 0, 0, 1]])


def jsonable(value):
    if isinstance(value, F):
        return str(value)
    if isinstance(value, dict):
        return {k: jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def experiment():
    blocks = [[0, 1], [2]]
    chain = memory_chain()
    projected = stationary_projection(chain, blocks)
    macro = Chain(projected.rows)
    forecasts = {name: asdict(history_forecast(chain, blocks, projected.stationary, word))
                 for name, word in [('A', [0]), ('AA', [0, 0]), ('BA', [1, 0])]}
    path_comparisons = 0
    distances = []
    for length in range(1, 9):
        original = path_law(chain, blocks, projected.stationary, length)
        if original != hidden_path_law(chain, blocks, projected.stationary, length):
            raise AssertionError('hidden-path reference disagreement')
        path_comparisons += 1
        approximation = path_law(macro, [[0], [1]], projected.block_stationary, length)
        distances.append({'symbols': length, 'tv': total_variation(original, approximation)})
    runs = []
    for transitions in range(31):
        probability = history_forecast(chain, blocks, projected.stationary, [0] * (transitions + 1)).probability
        conditional = probability / projected.block_stationary[0]
        closed_form = F(8, 9) * F(9, 10)**transitions + F(1, 9) * F(1, 5)**transitions
        if conditional != closed_form:
            raise AssertionError('consecutive-A closed form disagreement')
        runs.append({'transitions': transitions, 'true_conditional_probability': conditional,
                     'projected_probability': projected.rows[0][0]**transitions})

    weak = weak_chain()
    weak_projection = stationary_projection(weak, blocks)
    weak_distances = []
    for length in range(1, 8):
        original = path_law(weak, blocks, weak_projection.stationary, length)
        if original != hidden_path_law(weak, blocks, weak_projection.stationary, length):
            raise AssertionError('weak-example reference disagreement')
        path_comparisons += 1
        approximation = path_law(Chain(weak_projection.rows), [[0], [1]], weak_projection.block_stationary, length)
        distance = total_variation(original, approximation)
        if distance != 0:
            raise AssertionError('expected stationary weak lumping')
        weak_distances.append({'symbols': length, 'tv': distance})

    good = good_chain()
    two_blocks = [[0, 1], [2, 3]]
    good_audit = audit(good, two_blocks)
    for start in range(4):
        initial = [int(i == start) for i in range(4)]
        original = path_law(good, two_blocks, initial, 6)
        reference = hidden_path_law(good, two_blocks, initial, 6)
        macro_law = path_law(Chain(good_audit.quotient), [[0], [1]],
                             [int(start in b) for b in two_blocks], 6)
        if not original == reference == macro_law:
            raise AssertionError('strong quotient failed a point-mass initialization')
        path_comparisons += 1

    base_cases = [('memory', chain, blocks), ('strong', good, two_blocks),
                  ('cascade', cascade_chain(), [[0, 1], [2, 3], [4]]), ('weak', weak, blocks)]
    refinement_cases = []
    partition_candidates = 0
    for name, example, initial in base_cases:
        answer = refine(example, initial)
        reference, count = reference_refinement(example, initial)
        if answer.partition != reference:
            raise AssertionError('coarsest refinement reference disagreement')
        partition_candidates += count
        refinement_cases.append({'name': name, 'matrix': example.rows, 'initial': initial,
                                 'audit': asdict(audit(example, initial)), 'refinement': asdict(answer)})

    perturbations = []
    for epsilon in [F(0), F(1, 128), F(1, 32), F(1, 8)]:
        example = good_chain(epsilon)
        answer = refine(example, two_blocks)
        reference, count = reference_refinement(example, two_blocks)
        if answer.partition != reference:
            raise AssertionError('perturbed refinement disagreement')
        partition_candidates += count
        proj = stationary_projection(example, two_blocks)
        original = path_law(example, two_blocks, proj.stationary, 6)
        if original != hidden_path_law(example, two_blocks, proj.stationary, 6):
            raise AssertionError('perturbed path reference disagreement')
        path_comparisons += 1
        approximation = path_law(Chain(proj.rows), [[0], [1]], proj.block_stationary, 6)
        perturbations.append({'epsilon': epsilon, 'row_tv_defect': audit(example, two_blocks).max_row_tv,
                              'refined_blocks': len(answer.partition),
                              'six_symbol_stationary_path_tv': total_variation(original, approximation)})

    return {'data': 'Deterministically constructed rational transition matrices; no external dataset or fitted chain',
            'memory_example': {'projection': asdict(projected), 'forecasts': forecasts,
                               'path_distances': distances, 'consecutive_A': runs},
            'weak_example': {'projection': asdict(weak_projection), 'path_distances': weak_distances},
            'refinement_cases': refinement_cases, 'perturbations': perturbations,
            'summary': {'hidden_path_distribution_comparisons': path_comparisons,
                        'refinement_solution_comparisons': len(base_cases) + len(perturbations),
                        'exhaustive_partition_candidates': partition_candidates,
                        'consecutive_run_closed_form_checks': len(runs),
                        'memory_three_symbol_tv': distances[2]['tv'],
                        'memory_eight_symbol_tv': distances[-1]['tv'],
                        'cascade_block_counts': [len(p) for p in refinement_cases[2]['refinement']['history']]}}


def plot_report(report, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), layout='constrained')
    fig.suptitle('State aggregation: matching one step does not erase memory', fontsize=16)
    ax = axes[0, 0]
    forecasts = report['memory_example']['forecasts']
    names = ['A', 'AA', 'BA']
    ax.bar(names, [float(forecasts[name]['next_blocks'][1]) for name in names],
           color=['#64748b', '#0f766e', '#c2410c'])
    ax.set(xlabel='Observed history (all end in A)', ylabel='Probability of B next',
           ylim=(0, .55), title='Different histories, different next-step probabilities')
    for i, name in enumerate(names):
        value = forecasts[name]['next_blocks'][1]
        ax.text(i, float(value) + .015, str(value), ha='center')
    ax = axes[0, 1]
    runs = report['memory_example']['consecutive_A']
    ax.semilogy([r['transitions'] for r in runs], [float(r['true_conditional_probability']) for r in runs],
                color='#0f766e', label='True aggregated process')
    ax.semilogy([r['transitions'] for r in runs], [float(r['projected_probability']) for r in runs],
                '--', color='#c2410c', label='Stationary one-step projection')
    ax.set(xlabel='Additional consecutive A observations after Y0 = A',
           ylabel='Conditional run probability (log scale)', title='Run lengths expose hidden state persistence')
    ax.legend(frameon=False)
    ax = axes[1, 0]
    distances = report['memory_example']['path_distances']
    ax.plot([d['symbols'] for d in distances], [float(d['tv']) for d in distances], 'o-',
            color='#c2410c', label='Memory example')
    weak = report['weak_example']['path_distances']
    ax.plot([d['symbols'] for d in weak], [float(d['tv']) for d in weak], 's--',
            color='#0f766e', label='Weak example at stationarity')
    ax.set(xlabel='Observed word length (symbols, including time 0)', ylabel='Path-law total variation',
           title='Strong lumpability is stricter than a stationary check')
    ax.legend(frameon=False)
    ax = axes[1, 1]
    history = report['refinement_cases'][2]['refinement']['history']
    grid = [[next(b for b, block in enumerate(p) if i in block) for i in range(5)] for p in history]
    ax.imshow(grid, cmap=ListedColormap(['#ccfbf1', '#fed7aa', '#dbeafe', '#e9d5ff', '#fecdd3']),
              vmin=0, vmax=4, aspect='auto')
    for row, p in enumerate(history):
        for i in range(5):
            ax.text(i, row, str(grid[row][i]), ha='center', va='center', color='#0f172a')
    ax.set(xticks=range(5), yticks=range(3), yticklabels=['Initial: 3 blocks', 'Split: 4 blocks', 'Stable: 5 blocks'],
           xlabel='Original state', title='Splits propagate: two passes are necessary')
    fig.savefig(output / 'audit.png', dpi=160, metadata={'Software': 'state aggregation demo'})
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    report = experiment()
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'metrics.json').write_text(json.dumps(jsonable(report), indent=2, allow_nan=False) + '\n')
    plot_report(report, args.output)
    print(json.dumps(jsonable(report['summary']), indent=2))


if __name__ == '__main__':
    main()
