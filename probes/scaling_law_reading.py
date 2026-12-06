"""Arithmetic on the published e-means scaling laws (Table 2 of arXiv:2611.09501):
   alpha0 = min(0.824 k^-0.46 B^0.90 n^-0.45 T^-0.11, 1);  B = 0.035 k^0.13 n^0.88 T^0.81.
Reading: both laws are (almost) homogeneous in (k, B, n): they depend on m = n/k and m_B = B/k."""
import numpy as np
ak, aB, an, aT, ac = -0.46, 0.90, -0.45, -0.11, 0.824
bk, bn, bT, bc = 0.13, 0.88, 0.81, 0.035
print("degree of homogeneity of the step law in (k,B,n):", round(ak + aB + an, 3), " (0 = depends on ratios only)")
print("degree of homogeneity of the batch law in (k,n):  ", round(bk + bn, 3), " (1 = B/k depends on n/k only)")
print("step law in ratios : alpha0 = %.3f * m_B^%.2f * m^%.2f * k^%.2f * T^%.2f" % (ac, aB, an, ak + aB + an, aT))
print("batch law in ratios: m_B    = %.3f * m^%.2f * k^%.2f * T^%.2f" % (bc, bn, bk + bn - 1, bT))
# combined: alpha0 and theta0 as functions of m, T (ignoring k^{+-0.01}, rounding of B, and the cap at 1)
ea_m = aB * bn + an; ea_T = aB * bT + aT; ca = ac * bc ** aB
print("combined: alpha0 ~ %.4f * m^%.3f * T^%.3f" % (ca, ea_m, ea_T))
print("combined: updates M = T n / B ~ %.1f * m^%.2f * T^%.2f" % (1 / bc, 1 - bn, 1 - bT))
print("small-alpha thermal fraction theta0 = alpha0/(2 m_B) ~ %.3f * m^%.3f * T^%.3f" % (ca / (2 * bc), ea_m - bn, ea_T - bT))
print("             EMA window w = 1/theta0 ~ %.2f * m^%.3f * T^%.3f points per cluster" % (2 * bc / ca, bn - ea_m, bT - ea_T))
print()
print("  n        k      T |  m=n/k   B(law)  B(pow2)  m_B  alpha0  theta0=alpha0/((2-alpha0) m_B)  window(points/cluster)  updates")
for n, k, T in [(1e6, 16384, 5), (1e6, 16384, 3), (1e7, 65536, 3), (1e6, 1024, 5), (1e8, 262144, 5), (1e5, 256, 5), (1e7, 10000, 5)]:
    B = bc * k ** bk * n ** bn * T ** bT
    B2 = min(2 ** round(np.log2(B)), n)
    if n > 2e6:
        B2 = min(2 ** round(np.log2(B / 8)), n)     # the paper divides the batch law by 8 above 2M
    a0 = min(ac * k ** ak * B2 ** aB * n ** an * T ** aT, 1.0)
    mB = B2 / k
    th = a0 / ((2 - a0) * mB)
    print(f"{n:8.0e} {k:7d} {T:3d} | {n/k:7.1f} {B:8.0f} {B2:8.0f} {mB:5.1f}  {a0:5.3f}   {th:6.3%} -> end of cosine {0.1*a0/((2-0.1*a0)*mB):6.3%}     {1/th:8.1f}            {T*n/B2:6.0f}")
