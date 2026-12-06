"""The row of the paper's Table 5 for the library's cost-based revival (block 2 of 24 Nov; written after the run).

Table 5 gives each public implementation as the ratio of its median error (seeds 1-5) to the median error of Faiss
k-means (faiss25 of results/2026-11-22_baselines_cpu), in %. The arms C_cost and C_mass of
results/2026-11-24_cost_revival are runs of the library's own train() (pinned commit 6074b69e, laptop GPU), so they are
given the same way. For comparison the script also prints e-means and PISCES from the baselines, recomputed here; these
should match Table 5. The median per-seed differences against lloyd25 are in the analysis.txt of the run.

Run:  python at_scale/cost_revival_table5.py OUT     (OUT written once)
"""
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def medians(path, key, names):
    rows = [json.loads(l) for l in open(os.path.join(ROOT, path))]
    out = {}
    for nm in names:
        rs = [r for r in rows if r[key] == nm and r['seed'] in (1, 2, 3, 4, 5)]
        assert len(rs) == 5, (nm, len(rs))
        out[nm] = {m: float(np.median([r[m] for r in rs])) for m in ('train_mse', 'test_mse_paper', 'test_mse_aux')}
        out[nm]['revivals'] = float(np.median([r['revivals'] if 'revivals' in r else r['info']['splits'] for r in rs]))
    return out


def main(out):
    bl = medians('results/2026-11-22_baselines_cpu/runs.jsonl', 'method', ['faiss25', 'emeans_cpu', 'pisces'])
    cr = medians('results/2026-11-24_cost_revival/runs.jsonl', 'variant', ['C_cost', 'C_mass', 'R_mass'])
    ref = bl['faiss25']
    lines = ["Ratios of medians (seeds 1-5) to Faiss k-means (faiss25 of results/2026-11-22_baselines_cpu), in %",
             f"{'method':<34} {'revivals':>8} {'train':>7} {'test 5,000':>10} {'aux 100,000':>11}"]
    for label, d in (('e-means (CPU, release; baselines)', bl['emeans_cpu']), ('PISCES (CPU; baselines)', bl['pisces']),
                     ('R_mass (GPU, release train())', cr['R_mass']), ('C_mass (GPU, pinned, mass 0.1)', cr['C_mass']),
                     ('C_cost (GPU, pinned, default)', cr['C_cost'])):
        lines.append(f"{label:<34} {d['revivals']:8.0f} " + ' '.join(
            f"{100 * (d[m] / ref[m] - 1):+{w}.2f}" for m, w in (('train_mse', 7), ('test_mse_paper', 10),
                                                                 ('test_mse_aux', 11))))
    text = '\n'.join(lines) + '\n'
    print(text)
    with open(out, 'x') as f:
        f.write(text)


if __name__ == '__main__':
    main(sys.argv[1])
