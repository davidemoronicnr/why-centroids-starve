"""Table for probe 8b part 1: reheating Lloyd's stuck solutions while the spacing varies."""
import os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
for name in ('line5', 'square5'):
    D = json.load(open(os.path.join(HERE, f'probe8b_results_{name}.json')))
    P(f"\n{name} (k = 5, n = 6000, 200 starts; EMA: B = 256, 25 epochs, alpha0 = {D[0]['alpha0']:.2f}, cosine, no revival)")
    P("   spacing D   Lloyd stuck   EMA from the same starts: stuck   stuck solutions reheated: healed (epochs)   healed (independent)   segment bound on the exit action: median (range)")
    for r in D:
        if r['lloyd_stuck'] == 0:
            P(f"   {r['D']:<11} {r['lloyd_stuck']:<13} {r['ema_stuck']:<33} -")
            continue
        seg = np.array(r['lam_segment']); seg = seg[np.isfinite(seg)]
        P(f"   {r['D']:<11} {r['lloyd_stuck']:<13} {r['ema_stuck']:<33} {r['healed_epochs']}/{r['lloyd_stuck']} ({100*r['healed_epochs']/r['lloyd_stuck']:.0f}%)"
          f"{'':<22} {r['healed_iid']}/{r['lloyd_stuck']} ({100*r['healed_iid']/r['lloyd_stuck']:.0f}%)          {np.median(seg):.4f} ({seg.min():.4f}-{seg.max():.4f})")
open(os.path.join(HERE, 'probe8b_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
