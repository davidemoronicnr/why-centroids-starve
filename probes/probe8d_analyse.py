"""Table for probe 8d: what revival does as the share of the small blob varies."""
import os, json
HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, 'probe8d_results.json')))
lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)
P("two blobs 12 apart (sd 2 and 0.5), k = 8, n = 6000; EMA: B = 256, 25 epochs, alpha0 from the law, cosine, shuffled epochs")
P("columns: number of runs with 0 / 1 / 2 centroids on the small blob after the final assignment step; median loss / best")
P("   share w  points   share of one of two centroids / mean share   TRAP start (2 on the small blob)                         OPTIMUM start (1 on the small blob)")
P("                                                                  with revival            without revival              with revival            without revival")
for r in D:
    def f(key):
        v = r['runs'][key]
        return f"{v['small_final'][0]:>3}/{v['small_final'][1]:>3}/{v['small_final'][2]:>3}  loss {v['loss_final']/r['best']:.3f}"
    P(f"   {r['w']:<8} {r['n_small']:<8} {r['w']/2*8:<43.2f} {f('trap_rev'):<23} {f('trap_norev'):<28} {f('optimum_rev'):<23} {f('optimum_norev')}")
open(os.path.join(HERE, 'probe8d_analysis.txt'), 'w').write('\n'.join(lines) + '\n')
