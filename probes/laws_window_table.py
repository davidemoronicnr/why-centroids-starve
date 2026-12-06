"""The published scaling laws of e-means read in window units (derived; no experiment).

laws (arXiv:2611.09501):  B = 0.035 k^0.13 n^0.88 T^0.81  (divided by 8 above 2M points, rounded to a power of two)
                          alpha0 = min(0.824 k^-0.46 B^0.90 n^-0.45 T^-0.11, 1),  cosine from alpha0 to 0.1 alpha0
window (this note):       W = (2 - alpha) B / alpha points;  per cluster w = W / k;  in epochs W / n
escape capacity:          I(lambda) / kappa = sum_t alpha_t exp(-(w_t / 2 rho_t) lambda)
                          (lambda = local whitened barrier of a trap, in per-cluster units: lambda = k * Lambda;
                           kappa = prefactor, measured 0.1 in 1-D (probe 6c) and 0.025 in 2-D (probe 8c))
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import emeans_theory as et

def law(n, k, T, B=None):
    if B is None:
        B = 0.035 * k ** 0.13 * n ** 0.88 * T ** 0.81
        if n > 2e6:
            B /= 8
        B = int(2 ** round(np.log2(B)))
    a0 = min(0.824 * k ** -0.46 * B ** 0.90 * n ** -0.45 * T ** -0.11, 1.0)
    return B, a0

lines = []
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); lines.append(s)

P("setting (n, k, T)            m=n/k  B        pts/cluster  alpha0  updates  sum(alpha)  window per cluster (points)   window (epochs)    rho")
P("                                             per batch                                  peak     end                peak    end        peak  end")
rows = []
for (n, k, T, B) in ((1e6, 16384, 3, None), (1e6, 16384, 5, None), (1e6, 16384, 25, None), (1e7, 65536, 3, None), (1e8, 262144, 5, None), (1e7, 10000, 5, None),
                     (2.5e5, 4096, 3, None), (6000, 5, 25, 256), (6000, 5, 25, None)):
    n = int(n); B, a0 = law(n, k, T, B)
    M = int(T * (n // B)); al = et.cosine(a0, M)
    Pn = max(n // B, 1); f = B / n
    rho = np.array([et.rho_epoch(a, Pn, f) for a in al])
    w = (2 - al) * (B / k) / al
    rows.append((n, k, T, B, a0, M, al, w, rho))
    tag = f"({n:.0e}, {k}, {T})" + (" B by hand" if (n, k, T) == (6000, 5, 25) and B == 256 else "")
    P(f"{tag:<28} {n/k:<6.0f} {B:<8} {B/k:<12.1f} {a0:<7.2f} {M:<8} {al.sum():<11.1f} {w[0]:<8.0f} {w[-1]:<18.0f} {w[0]*k/n:<7.2f} {w[-1]*k/n:<10.2f} {rho[0]:.2f}  {rho[-1]:.2f}")

P("\nescape capacity I(lambda)/kappa = sum_t alpha_t exp(-(w_t / 2 rho_t) lambda): how many 'attempts' a run offers to a trap")
P("of local whitened barrier lambda; the trap is crossed with probability 1 - exp(-kappa * I/kappa).")
P("setting                       lambda=0   0.01    0.03    0.1     0.3    | lambda at which the crossing probability is 1/2:  kappa=0.03   kappa=0.1")
for (n, k, T, B, a0, M, al, w, rho) in rows:
    def cap(lam):
        return float(np.sum(al * np.exp(-w / (2 * rho) * lam)))
    def half(kappa):
        if kappa * cap(0) < np.log(2):
            return None
        lo, hi = 0.0, 10.0
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if kappa * cap(mid) > np.log(2):
                lo = mid
            else:
                hi = mid
        return lo
    h1, h2 = half(0.03), half(0.1)
    tag = f"({n:.0e}, {k}, {T}, B={B})"
    P(f"{tag:<29} {cap(0):<10.1f} {cap(0.01):<7.1f} {cap(0.03):<7.1f} {cap(0.1):<7.2f} {cap(0.3):<7.3f}|" + ' ' * 50 +
      f"{'never (<1/2 even at 0)' if h1 is None else f'{h1:.3f}':<13} {'never' if h2 is None else f'{h2:.3f}'}")
open(os.path.join(HERE, 'laws_window_table.txt'), 'w').write('\n'.join(lines) + '\n')
