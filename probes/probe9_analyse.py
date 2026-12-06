"""Table for probe 9: what carries the gain of the e-means update at k = 1024 (32 dimensions)."""
import os, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
order = ['lloyd25', 'lloyd100', 'em', 'em_norev', 'em_iid', 'em_tau0.03', 'em_tau0.3', 'em_full', 'em_full_norev', 'em_full_tau0.3']
desc = {'lloyd25': 'Lloyd, 25 epochs', 'lloyd100': 'Lloyd, 100 epochs', 'em': 'e-means update, 5 epochs (shuffled epochs, revival 0.1)', 'em_norev': '  without revival',
        'em_iid': '  independent batches', 'em_tau0.03': '  revival threshold 0.03', 'em_tau0.3': '  revival threshold 0.3',
        'em_full': 'no noise (full data at every update), revival 0.1', 'em_full_norev': '  no noise, no revival', 'em_full_tau0.3': '  no noise, revival threshold 0.3'}
for which, title in (('A', 'A: Zipf mixture of 2000 Gaussians, R^32'), ('B', 'B: one isotropic Gaussian, R^32')):
    runs = []
    for f in sorted(glob.glob(os.path.join(HERE, f'probe9_results_{which}_*.json'))):
        D = json.load(open(f)); runs += D['runs']; law = D['law']
    if not runs:
        continue
    P(f"\n{title}; n = 100,000, k = 1024 (n/k = 98), 3 seeds; law for T = 5: B = {law[0]}, alpha0 = {law[1]:.2f}")
    P("   variant                                                   train vs Lloyd-25   test vs Lloyd-25   after 20 more Lloyd epochs (train)   revivals   size cv   seconds")
    ref = {r['seed']: r for r in runs if r['variant'] == 'lloyd25'}
    for v in order:
        rs = [r for r in runs if r['variant'] == v]
        if not rs:
            continue
        tr = np.array([100 * (r['train'] / ref[r['seed']]['train'] - 1) for r in rs]); te = np.array([100 * (r['test'] / ref[r['seed']]['test'] - 1) for r in rs])
        po = np.array([100 * (r['polished'] / ref[r['seed']]['polished'] - 1) for r in rs])
        P(f"   {desc[v]:<57} {tr.mean():+6.2f}% ({tr.min():+.2f} to {tr.max():+.2f})   {te.mean():+6.2f}%            {po.mean():+6.2f}%"
          f"                              {np.mean([r['revived'] for r in rs]):6.0f}     {np.mean([r['cv'] for r in rs]):.2f}      {np.mean([r['seconds'] for r in rs]):.1f}")
open(os.path.join(HERE, 'probe9_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
