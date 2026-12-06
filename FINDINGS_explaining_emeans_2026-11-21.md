# Findings of 21 November 2026: probes on "explaining e-means"

Companion of `EXPLAINING_EMEANS.md`, which gives the account; this file gives, for each probe,
what was fixed before the run, the printed output of the stored run, and what went wrong.
Scripts and stored results are in `probes/` (and `at_scale/emeans_np.py`). The outputs below
are copied from the `*_analysis.txt` files by a script, not retyped.

Everything uses my own NumPy code. "EMA update" is the update of Algorithm 1 of the e-means
paper (decayed sums and counts); "the e-means update" adds the cosine step, revival and the
final averaging. Nothing was run with `faiss.contrib.e_means`, on real embeddings or on a GPU.

Order in which the probes were designed (each after seeing the previous ones; each with its
settings written in its docstring before its own run): 6, 6c, 7, 8, 8b, 8c, 8d, 9, 9b, 10, 10b.

Notation: `W = (2-alpha) B / alpha` is the EMA window in points; rho the variance factor of
shuffled epochs; Lambda an exit action (`Lambda_exit` exact on a grid for k = 2, `Lambda_segment`
along the straight segment to the saddle, `Lambda_frozen` with the statistics of the minimum).

---

## 0. Library and checks

`emeans_theory.py`: exact 1-D merge tree that also returns the saddle configuration of every
bar; exact merge tree for k = 2 in R^d by enumeration of the linear dichotomies; the three
exit actions; the variance factor of shuffled epochs; EMA dynamics vectorised over runs (any
dimension, and a fast 1-D version); first-passage simulation. `test_theory.py`:

```
1. 1-D, k=3, six data sets: bars identical to yesterday's code: True; 1 macroscopic bars; max |F(saddle) - death| / death = 4.3e-11
   k=2, d=2, n=27, trial 0: 352 dichotomies; exact bars [[8.185, 9.119], [10.215, 10.94]]; grid (step 0.35) [[8.22, 9.121], [10.223, 10.918]]
   k=2, d=2, n=27, trial 1: 352 dichotomies; exact bars [[9.45, 11.273], [10.316, 11.8]]; grid (step 0.35) [[9.467, 11.282], [10.336, 11.808]]
   k=2, d=2, n=27, trial 2: 352 dichotomies; exact bars [[8.727, 9.841], [9.645, 10.073]]; grid (step 0.35) [[8.739, 9.843], [9.685, 10.077]]
2. k=2 in the plane: same number of macroscopic bars as the brute-force grid in 3/3 trials; largest difference 0.5% of the optimum; max |F(saddle)-death|/death = 1.7e-09; max |Lloyd(minimum)-birth|/birth = 1.3e-15
3. k=2, d=3, n=40: 9920 dichotomies, 29680 edges, 0.2s; 6 macroscopic bars; max |F(saddle)-death|/death = 6.2e-10; max |Lloyd(minimum)-birth|/birth = 6.0e-16
4. one cluster (k=1), n=600: variance of the EMA centroid / (var * alpha / ((2-alpha) B))
   alpha   B    batches/epoch   independent batches   epochs: measured   epochs: formula
   0.05   60   10              0.989                 0.151              0.150
   0.1    60   10              0.992                 0.272              0.272
   0.2    60   10              1.004                 0.463              0.457
   0.4    120  5               1.024                 0.470              0.477
   0.8    20   30              1.004                 0.946              0.951
   0.2    20   30              0.999                 0.746              0.744
   0.05   180  3               1.025                 0.136              0.139
   0.8    180  3               0.988                 0.628              0.612
   0.4    60   10              1.006                 0.664              0.675
   largest relative gap between measured and formula (epochs): 2.8%
```

The first version of the variance factor assumed that an epoch uses every point; with n = 600
and B = 180 an epoch leaves 60 points out and the formula was off by a factor 3 at small
alpha. It was corrected (fraction `f = B/n` instead of 1/P) before any probe used it.

---

## 1. Probe 6: which quantity governs the escape? (`probe6_temperature.py`, `probe6_analyse.py`)

Fixed before the run: 1-D mixtures, n = 600; four families (k = 3 and k = 2, equal or unequal
blob spreads); every spurious minimum with persistence at least 0.1 % of its loss and no empty
cluster; EMA update started at the minimum, constant alpha in {0.05, 0.1, 0.2, 0.4, 0.8},
B in {20, 60, 180}, shuffled epochs and independent batches, 300 updates, 40 runs per cell;
event "down" = Lloyd from the final centroids ends below the minimum; the list of predictors.

```
minima: 61  k3_equal: 28, k3_unequal: 25, k2_equal: 1, k2_unequal: 7
cells (M=300): 1830, runs: 73200; overall escape fraction (down): 0.172; left the basin: 0.337
persistence / birth: min 0.0011, median 0.036, max 0.408
Lambda_frozen / (pers/birth): median 10.24 (quartiles 6.47-15.99); Lambda_segment / (pers/birth): median 1.36 (quartiles 1.09-1.95)
k=2 minima: Lambda_exit (grid quasi-potential) / Lambda_segment / Lambda_frozen / pers/birth
   k2_equal    ds 33  exit 0.1681  segment 0.1800  frozen 1.1965  pers/birth 0.1227
   k2_unequal  ds 0   exit 0.0737  segment 0.0769  frozen 0.3111  pers/birth 0.0856
   k2_unequal  ds 11  exit 0.1581  segment 0.2186  frozen 1.7659  pers/birth 0.0961
   k2_unequal  ds 17  exit 0.0005  segment 0.0017  frozen 0.0056  pers/birth 0.0016
   k2_unequal  ds 21  exit 0.0357  segment 0.0373  frozen 0.6344  pers/birth 0.0338
   k2_unequal  ds 32  exit 0.0727  segment 0.0859  frozen 0.4463  pers/birth 0.0440
   k2_unequal  ds 34  exit 0.0335  segment 0.0650  frozen 0.4956  pers/birth 0.0197
   k2_unequal  ds 39  exit 0.0111  segment 0.0131  frozen 0.0503  pers/birth 0.0064

ALL minima, M = 300, both samplings: 1830 cells, 73200 runs, escape fraction 0.172
   constant model: NLL/run 0.4598
   predictor                                   logistic(log x): NLL/run  half-escape at   | cloglog a+log(alpha M)-b x: NLL/run   b
   r_old = persistence / thermal loss (20 Nov)  0.1907                      0.683         | 0.1760                              1.167
   (W/2) pers/birth                             0.1907                      0.774         | 0.1826                              1.107
   (W/2rho) pers/birth                          0.1724                      0.974         | 0.1719                              1.041
   (W/2) Lambda_frozen                          0.2031                      6.137         | 0.1770                              0.110
   (W/2rho) Lambda_frozen                       0.1790                      8.127         | 0.1631                              0.108
   (W/2) Lambda_segment                         0.1860                      1.062         | 0.1721                              0.811
   (W/2rho) Lambda_segment                      0.1650                      1.356         | 0.1587                              0.779
   (W/2rho_max) Lambda_segment                  0.1694                      1.272         | 0.1616                              0.796

epoch sampling only (as e-means does): 915 cells, 36600 runs, escape fraction 0.137
   constant model: NLL/run 0.3989
   predictor                                   logistic(log x): NLL/run  half-escape at   | cloglog a+log(alpha M)-b x: NLL/run   b
   r_old = persistence / thermal loss (20 Nov)  0.1521                      0.471         | 0.1306                              1.795
   (W/2) pers/birth                             0.1530                      0.545         | 0.1371                              1.666
   (W/2rho) pers/birth                          0.1352                      0.832         | 0.1322                              1.279
   (W/2) Lambda_frozen                          0.1708                      3.938         | 0.1390                              0.155
   (W/2rho) Lambda_frozen                       0.1396                      6.768         | 0.1245                              0.137
   (W/2) Lambda_segment                         0.1508                      0.731         | 0.1326                              1.189
   (W/2rho) Lambda_segment                      0.1277                      1.154         | 0.1209                              0.975
   (W/2rho_max) Lambda_segment                  0.1324                      1.012         | 0.1226                              1.056

independent batches only: 915 cells, 36600 runs, escape fraction 0.208
   constant model: NLL/run 0.5116
   predictor                                   logistic(log x): NLL/run  half-escape at   | cloglog a+log(alpha M)-b x: NLL/run   b
   r_old = persistence / thermal loss (20 Nov)  0.2065                      0.992         | 0.1950                              0.958
   (W/2) pers/birth                             0.2056                      1.100         | 0.2024                              0.924
   (W/2rho) pers/birth                          0.2056                      1.100         | 0.2024                              0.924
   (W/2) Lambda_frozen                          0.2136                      9.423         | 0.1911                              0.095
   (W/2rho) Lambda_frozen                       0.2136                      9.423         | 0.1911                              0.095
   (W/2) Lambda_segment                         0.1979                      1.540         | 0.1866                              0.684
   (W/2rho) Lambda_segment                      0.1979                      1.540         | 0.1866                              0.684
   (W/2rho_max) Lambda_segment                  0.1979                      1.540         | 0.1866                              0.684
```

```
half-escape threshold per setting (logistic in log x, slope shared within the setting)
   alpha  B    sampling   rho    r_old    (W/2rho) Lambda_segment
   0.05   20   epochs    0.36   (escape fraction 0.016: no transition inside the data)
   0.05   20   indep.    1.00     0.417    0.738
   0.05   60   epochs    0.15   (escape fraction 0.000: no transition inside the data)
   0.05   60   indep.    1.00     0.842    1.274
   0.05   180  epochs    0.14   (escape fraction 0.000: no transition inside the data)
   0.05   180  indep.    1.00   (escape fraction 0.006: no transition inside the data)
   0.1    20   epochs    0.56     0.221    0.699
   0.1    20   indep.    1.00     0.509    0.901
   0.1    60   epochs    0.27   (escape fraction 0.008: no transition inside the data)
   0.1    60   indep.    1.00     0.681    1.146
   0.1    180  epochs    0.18   (escape fraction 0.000: no transition inside the data)
   0.1    180  indep.    1.00   (escape fraction 0.029: no transition inside the data)
   0.2    20   epochs    0.74     0.391    0.931
   0.2    20   indep.    1.00     0.737    1.226
   0.2    60   epochs    0.46     0.291    1.040
   0.2    60   indep.    1.00     0.801    1.334
   0.2    180  epochs    0.25   (escape fraction 0.012: no transition inside the data)
   0.2    180  indep.    1.00     1.468    1.886
   0.4    20   epochs    0.87     0.825    1.530
   0.4    20   indep.    1.00     1.108    1.806
   0.4    60   epochs    0.67     0.341    0.859
   0.4    60   indep.    1.00     1.282    1.960
   0.4    180  epochs    0.39     0.495    1.638
   0.4    180  indep.    1.00     1.491    1.972
   0.8    20   epochs    0.95     1.361    2.483
   0.8    20   indep.    1.00     1.638    2.868
   0.8    60   epochs    0.86     0.719    1.270
   0.8    60   indep.    1.00     1.289    1.950
   0.8    180  epochs    0.61     0.392    0.859
   0.8    180  indep.    1.00     1.682    1.978
   spread of thresholds across 22 settings, r_old: max/min = 7.6x, geometric sd factor = 1.82
   spread of thresholds across 22 settings, new: max/min = 4.1x, geometric sd factor = 1.48

escape fraction by sampling scheme (same minima, same alpha and B)
   alpha  B     rho(avg)  epochs   independent
   0.05   20    0.363     0.016    0.063
   0.05   60    0.150     0.000    0.030
   0.05   180   0.139     0.000    0.006
   0.1    20    0.558     0.061    0.141
   0.1    60    0.272     0.008    0.064
   0.1    180   0.178     0.000    0.029
   0.2    20    0.744     0.184    0.265
   0.2    60    0.457     0.049    0.139
   0.2    180   0.252     0.012    0.071
   0.4    20    0.875     0.409    0.470
   0.4    60    0.675     0.130    0.279
   0.4    180   0.388     0.049    0.142
   0.8    20    0.951     0.686    0.706
   0.8    60    0.856     0.338    0.457
   0.8    180   0.612     0.109    0.260

per-minimum Spearman correlation between escape fraction and the window over the 30 settings (58 minima with some variation):
   nominal window W: median -0.749;  effective window W/rho: median -0.758;  W/rho better in 42/58 minima

alpha=0.2, B=60, epochs: escape fraction M=300: 0.049, M=1200: 0.069

alpha=0.2, B=60, independent: escape fraction M=300: 0.139, M=1200: 0.218
```

What it shows: sampling by shuffled epochs lowers the escape fraction at every setting
(0.137 against 0.208 overall; 0.000 against 0.030 at alpha = 0.05, B = 60, where rho = 0.15);
every predictor improves when the window is divided by rho; the window times the segment
action is the best of the predictors fixed in advance, and the frozen statistics are ten
times too large. What failed: the collapse across settings is poor (thresholds still spread
4-fold), and a parameter-free prediction from the first-passage time of an AR(1) process,
tried on the k = 2 minima, over-predicts escapes several-fold. Two causes were identified and
removed in probe 6c: the event is not a first passage (for the smallest barrier the runs end
in the lower basin in 40-80 % of cases at most settings, however small the window, because
the system hops back and forth), and the grid used for `Lambda_exit` (step 0.08) was too
coarse for the smallest barriers.

---

## 2. Probe 6c: Arrhenius test with an exact exit action (`probe6c_arrhenius.py`, `probe6c_analyse.py`)

Fixed before the run: 1-D, k = 2, n = 2,000; the first 12 spurious minima per family (equal or
unequal spreads) with `Lambda_exit` in [0.003, 0.1], computed on a 400 x 400 grid of a box
around minimum and saddle (grid 200 against 400: within 3 %); alpha in {0.1, 0.3}; B chosen so
that `(W/2) Lambda_exit` is 2, 3, 4, 5, 6, 7.5; 200 runs of 400 updates; event = first update
after which Lloyd ends below the minimum, checked at every update; rate = exits after a
burn-in of 3/alpha updates over the time at risk; Poisson regression of log rate on W.

```
family A: 12 minima kept out of 31 spurious minima scanned in 320 data sets
family B: 12 minima kept out of 24 spurious minima scanned in 235 data sets
minima: 24; Lambda_exit from 0.0055 to 0.0992
cheap proxies relative to the exact exit action Lambda_exit:
   Lambda_segment / Lambda_exit: median 1.08, quartiles 1.05-1.14, range 1.01-1.77
   Lambda_frozen  / Lambda_exit: median 8.06, quartiles 5.31-12.87, range 2.91-25.93
   (pers/birth)   / Lambda_exit: median 0.90, quartiles 0.61-0.98, range 0.35-1.51

Arrhenius fits log rate = c - (Lambda_fit/2) W: 72 groups (minimum x alpha x sampling) with at least 15 exits
Lambda_fit / Lambda_exit
   independent batches, alpha=0.1: n=18  median 1.09, quartiles 0.96-1.15, range 0.74-1.25
   independent batches, alpha=0.3: n=24  median 1.10, quartiles 1.07-1.17, range 0.63-1.31
   shuffled epochs, window W/rho, alpha=0.1: n=11  median 1.37, quartiles 1.11-1.48, range 0.92-2.25
   shuffled epochs, window W/rho, alpha=0.3: n=19  median 1.36, quartiles 1.22-1.63, range 0.63-2.51
   shuffled epochs, nominal window W (no correction), alpha=0.1: n=11  median 1.81, quartiles 1.45-2.31, range 1.18-3.48
   shuffled epochs, nominal window W (no correction), alpha=0.3: n=19  median 1.69, quartiles 1.43-2.07, range 0.70-3.53
other references (independent batches, both alpha)
   Lambda_fit / Lambda_exit        median 1.10, quartiles 1.03-1.16; scatter (sd of log ratio) 0.15
   Lambda_fit / Lambda_segment     median 1.00, quartiles 0.86-1.08; scatter (sd of log ratio) 0.18
   Lambda_fit / Lambda_frozen      median 0.14, quartiles 0.09-0.17; scatter (sd of log ratio) 0.53
   Lambda_fit / persistence/birth  median 1.29, quartiles 1.10-2.05; scatter (sd of log ratio) 0.37
   median relative standard error of one fitted slope: 0.09

pooled fit, log rate = c(group) - s * (W/2rho) * Lambda: s = 1 means the exponent is exactly the predicted one
   reference            independent batches: s, NLL      shuffled epochs with W/rho: s, NLL      shuffled epochs, nominal W: s
   Lambda_exit          1.053    -21633.2             1.238    -11705.0                    1.483
   Lambda_segment       0.934    -21591.2             1.127    -11697.8                    1.351
   Lambda_frozen        0.123    -20861.1             0.207    -11437.7                    0.248
   persistence/birth    1.330    -21257.1             1.790    -11544.3                    2.136
   Lambda_exit, alpha=0.1: independent s = 1.010 (1411 exits); epochs with W/rho s = 1.293 (505 exits)
   Lambda_exit, alpha=0.3: independent s = 1.063 (5429 exits); epochs with W/rho s = 1.231 (3148 exits)

prefactor exp(c)/alpha (independent batches): median 0.10, quartiles 0.07-0.12  (one-dimensional Kramers at x=4: sqrt(x/pi) = 1.13)

raw counts at the same (alpha, B): independent batches 6840 exits in 17257974 run-updates at risk; shuffled epochs 3653 exits in 17933556
```

(The two runtime warnings printed by the script concern a group with no exit and do not
affect the fits.) Panel a of `explaining_emeans.png` plots the rates.

---

## 3. Probe 7: locality (`probe7_locality.py`, `probe7_analyse.py`)

Fixed before the run: the first 10 minima of the k = 3 families of probe 6 for which probe 6
measured an escape fraction in [0.2, 0.8] at B0 in {20, 60} (shuffled epochs), with that
setting; G = 1, 2, 4, 8, 16 copies of the data on a line, copy 1 in the trap and the others at
the optimum of the base landscape; `B = G B0` (and, as a contrast, `B = B0`); 100 runs of 300
updates; event = the loss of the points of copy 1, after Lloyd, is below its starting value
minus half the gap to the next lower minimum.

```
10 base traps (1-D, k=3, n0=600), 100 runs per cell, 300 updates
largest displacement of the trap centroids when the chain is relaxed with Lloyd (chain layout): 0.000

FAR copies, B = G*B0, shuffled epochs
   G    k     escape fraction (pooled)   mean r_old   mean x      per base: b0 b1 b2 b3 b4 b5 b6 b7 b8 b9
   1    3     0.496 +- 0.016                 0.904     1.69      0.45 0.49 0.49 0.36 0.50 0.64 0.81 0.23 0.48 0.51
   2    6     0.491 +- 0.016                 0.500     1.69      0.46 0.54 0.50 0.34 0.65 0.57 0.76 0.30 0.33 0.46
   4    12    0.499 +- 0.016                 0.265     1.69      0.41 0.52 0.61 0.36 0.59 0.58 0.73 0.32 0.33 0.54
   8    24    0.480 +- 0.016                 0.137     1.69      0.44 0.45 0.58 0.31 0.52 0.50 0.77 0.46 0.29 0.48
   16   48    0.482 +- 0.016                 0.070     1.69      0.47 0.48 0.58 0.23 0.56 0.58 0.71 0.36 0.39 0.46

FAR copies, B = G*B0, independent batches
   G    k     escape fraction (pooled)   mean r_old   mean x      per base: b0 b1 b2 b3 b4 b5 b6 b7 b8 b9
   1    3     0.712 +- 0.014                 0.904     1.44      0.51 0.53 0.95 0.75 0.89 0.58 0.81 0.52 0.65 0.93
   2    6     0.688 +- 0.015                 0.500     1.44      0.39 0.50 0.92 0.78 0.79 0.66 0.84 0.38 0.69 0.93
   4    12    0.710 +- 0.014                 0.265     1.44      0.46 0.55 0.93 0.82 0.88 0.53 0.88 0.49 0.67 0.89
   8    24    0.693 +- 0.015                 0.137     1.44      0.50 0.62 0.94 0.70 0.87 0.59 0.79 0.42 0.66 0.84
   16   48    0.691 +- 0.015                 0.070     1.44      0.45 0.58 0.91 0.75 0.80 0.54 0.90 0.45 0.69 0.84

CHAIN (copies 4 apart), B = G*B0, shuffled epochs
   G    k     escape fraction (pooled)   mean r_old   mean x      per base: b0 b1 b2 b3 b4 b5 b6 b7 b8 b9
   1    3     0.502 +- 0.016                 0.904     1.69      0.41 0.47 0.62 0.25 0.69 0.67 0.84 0.24 0.42 0.41
   2    6     0.472 +- 0.016                 0.500     1.69      0.37 0.38 0.49 0.40 0.52 0.68 0.79 0.32 0.33 0.44
   4    12    0.470 +- 0.016                 0.265     1.69      0.44 0.44 0.47 0.34 0.54 0.57 0.80 0.37 0.33 0.40
   8    24    0.519 +- 0.016                 0.137     1.69      0.43 0.47 0.64 0.35 0.59 0.61 0.81 0.37 0.46 0.46
   16   48    0.501 +- 0.016                 0.070     1.69      0.50 0.48 0.54 0.34 0.66 0.54 0.78 0.32 0.36 0.49

FAR copies, B = B0 fixed, shuffled epochs
   G    k     escape fraction (pooled)   mean r_old   mean x      per base: b0 b1 b2 b3 b4 b5 b6 b7 b8 b9
   1    3     0.488 +- 0.016                 0.904     1.69      0.40 0.51 0.60 0.32 0.59 0.63 0.71 0.32 0.36 0.44
   2    6     0.861 +- 0.011                 0.245     0.78      0.42 0.85 0.99 0.95 0.98 0.58 0.96 1.00 0.92 0.96
   4    12    0.856 +- 0.011                 0.065     0.37      0.41 0.77 1.00 0.96 1.00 0.53 0.97 0.93 1.00 0.99
   8    24    0.815 +- 0.012                 0.017     0.18      0.50 0.68 0.94 0.87 0.99 0.52 0.87 0.82 0.97 0.99

homogeneity across G, layout far, epochs: per-base chi-square p-values: 0.93 0.74 0.33 0.25 0.22 0.40 0.52 0.01 0.05 0.75

homogeneity across G, layout far, independent: per-base chi-square p-values: 0.45 0.49 0.82 0.37 0.14 0.36 0.17 0.29 0.97 0.09

homogeneity across G, layout chain, epochs: per-base chi-square p-values: 0.45 0.61 0.05 0.26 0.06 0.18 0.85 0.27 0.22 0.70
```

Caveat: in the "chain" layout the copies are 4 apart and the relaxed configuration is
unchanged, so the copies do not interact there either. The probe shows how the quantities
scale under replication; it does not test interacting neighbours.

---

## 4. The published laws in window units (`laws_window_table.py`; arithmetic, no experiment)

```
setting (n, k, T)            m=n/k  B        pts/cluster  alpha0  updates  sum(alpha)  window per cluster (points)   window (epochs)    rho
                                             per batch                                  peak     end                peak    end        peak  end
(1e+06, 16384, 3)            61     65536    4.0          0.36    45       9.1         18       214                0.30    3.51       0.75  0.18
(1e+06, 16384, 5)            61     65536    4.0          0.34    75       14.3        19       228                0.32    3.74       0.73  0.17
(1e+06, 16384, 25)           61     262144   16.0         1.00    75       41.7        16       303                0.26    4.96       0.74  0.28
(1e+07, 65536, 3)            153    65536    1.0          0.07    456      17.1        28       293                0.19    1.92       0.83  0.27
(1e+08, 262144, 5)           381    1048576  4.0          0.15    475      38.3        51       543                0.13    1.42       0.88  0.34
(1e+07, 10000, 5)            1000   65536    6.6          0.15    760      63.9        79       852                0.08    0.85       0.92  0.48
(2e+05, 4096, 3)             61     16384    4.0          0.37    45       9.3         18       211                0.29    3.46       0.75  0.18
(6e+03, 5, 25) B by hand     1200   256      51.2         0.81    575      256.2       75       1215               0.06    1.01       0.94  0.43
(6e+03, 5, 25)               1200   1024     204.8        1.00    125      69.2        205      3885               0.17    3.24       0.83  0.27

escape capacity I(lambda)/kappa = sum_t alpha_t exp(-(w_t / 2 rho_t) lambda): how many 'attempts' a run offers to a trap
of local whitened barrier lambda; the trap is crossed with probability 1 - exp(-kappa * I/kappa).
setting                       lambda=0   0.01    0.03    0.1     0.3    | lambda at which the crossing probability is 1/2:  kappa=0.03   kappa=0.1
(1e+06, 16384, 3, B=65536)    9.1        6.9     4.7     1.55    0.098  |                                                  never (<1/2 even at 0) 0.010
(1e+06, 16384, 5, B=65536)    14.3       10.6    7.0     2.10    0.104  |                                                  never (<1/2 even at 0) 0.030
(1e+06, 16384, 25, B=262144)  41.7       30.7    20.7    7.14    0.557  |                                                  0.024         0.102
(1e+07, 65536, 3, B=65536)    17.1       12.2    7.5     1.70    0.038  |                                                  never (<1/2 even at 0) 0.033
(1e+08, 262144, 5, B=1048576) 38.3       23.0    10.6    0.99    0.002  |                                                  0.010         0.042
(1e+07, 10000, 5, B=65536)    63.9       31.9    10.7    0.36    0.000  |                                                  0.016         0.039
(2e+05, 4096, 3, B=16384)     9.3        7.0     4.8     1.62    0.108  |                                                  never (<1/2 even at 0) 0.011
(6e+03, 5, 25, B=256)         256.2      123.0   42.1    1.66    0.000  |                                                  0.042         0.068
(6e+03, 5, 25, B=1024)        69.2       10.0    0.6     0.00    0.000  |                                                  0.005         0.012
```

The last two rows are the toy of probe 8 (batch 256 chosen by hand, as on the blog, and the
batch the law would give).

---

## 5. Probe 8: layouts in the plane (`toy2d.py`, `probe8_toys.py`, `probe8_analyse.py`)

The blog gives its four layouts in words only; the numbers in `toy2d.py` are mine. The
spacing was chosen on Lloyd alone (a preliminary scan of Lloyd's stuck rate at spacings 4, 6,
8, then 6.5 and 7) so that Lloyd's rate is of the order of the blog's; the "two sizes" layout
was changed once (weights 0.88 / 0.12, spreads 2 / 0.5) so that Lloyd's most frequent bad
state is the one the blog describes. Fixed before the run: n = 6,000, 200 starts (random data
points), the same starts for every method; the seven methods; 25 epochs, B = 256, alpha0
from the law. Columns: loss after the final assignment step more than 1 % above the best
("worse"), the same after Lloyd to convergence ("basin"), centroids-per-blob vector different
from the best run's ("occupancy").

```

two_sizes: k=8, spacing D=6.0, n=6000, 200 starts; best loss 1.6217, its centroids-per-blob (7, 1);  blog: Lloyd 26%, e-means 3.5%
   method                 alpha0   worse>1%   basin>1%   occupancy   median loss/best (stuck runs)   most frequent stuck occupancy
   lloyd                  -         39.5%      39.5%      24.5%       1.105                         (6, 2) x37
   em_T25                 0.65      25.0%      25.0%      24.5%       1.105                         (6, 2) x39
   em_T5                  0.78      37.0%      34.0%      25.0%       1.105                         (6, 2) x39
   em_T25_norev           0.65      26.5%      26.5%      24.0%       1.105                         (6, 2) x37
   em_T25_iid_norev       0.65      28.5%      27.0%      24.5%       1.105                         (6, 2) x36
   em_T25_cold_norev      0.65      37.0%      35.5%      24.5%       1.105                         (6, 2) x38
   em_T25_full_norev      0.65      40.5%      40.5%      24.5%       1.105                         (6, 2) x37

grid9: k=10, spacing D=6.0, n=6000, 200 starts; best loss 1.9102, its centroids-per-blob (1, 1, 2, 1, 1, 1, 1, 1, 1);  blog: Lloyd 43%, e-means 4%
   method                 alpha0   worse>1%   basin>1%   occupancy   median loss/best (stuck runs)   most frequent stuck occupancy
   lloyd                  -         45.0%      45.0%      44.5%       1.591                         (3, 1, 1, 1, 0, 1, 1, 1, 1) x10
   em_T25                 0.59      21.5%      21.5%      21.5%       1.030                         (1, 1, 1, 1, 1, 2, 1, 1, 1) x9
   em_T5                  0.70      39.5%      36.0%      36.0%       1.582                         (1, 1, 1, 1, 1, 2, 1, 1, 1) x10
   em_T25_norev           0.59      22.0%      22.0%      22.0%       1.030                         (1, 2, 1, 1, 1, 1, 1, 1, 1) x7
   em_T25_iid_norev       0.59      23.5%      23.0%      23.0%       1.029                         (1, 1, 1, 1, 1, 2, 1, 1, 1) x12
   em_T25_cold_norev      0.59      41.0%      40.0%      40.0%       1.588                         (1, 1, 1, 1, 1, 2, 1, 1, 1) x10
   em_T25_full_norev      0.59      46.0%      46.0%      46.0%       1.591                         (3, 1, 1, 1, 0, 1, 1, 1, 1) x10

square5: k=5, spacing D=6.5, n=6000, 200 starts; best loss 1.9533, its centroids-per-blob (1, 1, 1, 1, 1);  blog: Lloyd 15.5%, e-means 0%
   method                 alpha0   worse>1%   basin>1%   occupancy   median loss/best (stuck runs)   most frequent stuck occupancy
   lloyd                  -         13.5%      13.5%      13.5%       4.524                         (1, 1, 1, 2, 0) x7
   em_T25                 0.81       2.5%       2.5%       2.5%       4.524                         (1, 1, 0, 2, 1) x2
   em_T5                  0.97       5.5%       5.0%       5.0%       4.555                         (1, 2, 1, 1, 0) x3
   em_T25_norev           0.81       4.0%       4.0%       4.0%       4.522                         (1, 1, 1, 2, 0) x4
   em_T25_iid_norev       0.81       0.0%       0.0%       0.0%         nan                         -
   em_T25_cold_norev      0.81      14.5%      14.0%      14.0%       4.524                         (1, 1, 1, 2, 0) x7
   em_T25_full_norev      0.81      14.5%      14.5%      14.5%       4.524                         (1, 1, 1, 2, 0) x7

line5: k=5, spacing D=7.0, n=6000, 200 starts; best loss 1.9916, its centroids-per-blob (1, 1, 1, 1, 1);  blog: Lloyd 46%, e-means 0%
   method                 alpha0   worse>1%   basin>1%   occupancy   median loss/best (stuck runs)   most frequent stuck occupancy
   lloyd                  -         47.5%      47.5%      47.5%       2.522                         (1, 1, 0, 1, 2) x54
   em_T25                 0.81      48.5%      48.5%      48.5%       2.518                         (1, 1, 0, 1, 2) x56
   em_T5                  0.97      47.5%      47.5%      47.5%       2.520                         (1, 1, 0, 1, 2) x53
   em_T25_norev           0.81      45.5%      45.5%      45.5%       2.518                         (1, 1, 0, 1, 2) x54
   em_T25_iid_norev       0.81      45.5%      45.5%      45.5%       2.518                         (1, 1, 0, 1, 2) x55
   em_T25_cold_norev      0.81      47.0%      47.0%      47.0%       2.522                         (1, 1, 0, 1, 2) x53
   em_T25_full_norev      0.81      47.5%      47.5%      47.5%       2.522                         (1, 1, 0, 1, 2) x54
```

The runs with revival were made twice: first with a split `c (1 + delta)` / `c (1 - delta)`
on all coordinates, then with alternating signs across coordinates as the paper specifies
(its Appendix H.1, read after the first run). The table is from the second; the percentages
are the same in both.

---

## 6. Probe 8b: reheating stuck solutions while the spacing varies (`probe8b_reheat.py`, `probe8b_analyse.py`)

Fixed before the run: line and square layouts, spacing 4.5 to 8; Lloyd from 200 starts; every
stuck solution (centroids-per-blob not (1,1,1,1,1)) is the start of a run of the schedule of
probe 8 without revival, with shuffled epochs and with independent batches; healed = the
vector is (1,1,1,1,1) after a final Lloyd.

```

line5 (k = 5, n = 6000, 200 starts; EMA: B = 256, 25 epochs, alpha0 = 0.81, cosine, no revival)
   spacing D   Lloyd stuck   EMA from the same starts: stuck   stuck solutions reheated: healed (epochs)   healed (independent)   segment bound on the exit action: median (range)
   4.5         2             0                                 2/2 (100%)                       2/2 (100%)          0.0002 (0.0001-0.0003)
   5.0         0             0                                 -
   5.5         38            0                                 38/38 (100%)                       38/38 (100%)          0.0162 (0.0021-0.0342)
   6.0         33            11                                21/33 (64%)                       31/33 (94%)          0.0259 (0.0001-0.0266)
   6.5         86            19                                60/86 (70%)                       79/86 (92%)          0.0334 (0.0000-0.0707)
   7.0         87            83                                0/87 (0%)                       4/87 (5%)          0.0577 (0.0512-0.0678)
   8.0         112           88                                26/112 (23%)                       27/112 (24%)          0.1049 (0.0219-0.1475)

square5 (k = 5, n = 6000, 200 starts; EMA: B = 256, 25 epochs, alpha0 = 0.81, cosine, no revival)
   spacing D   Lloyd stuck   EMA from the same starts: stuck   stuck solutions reheated: healed (epochs)   healed (independent)   segment bound on the exit action: median (range)
   4.5         0             0                                 -
   5.0         0             0                                 -
   5.5         6             0                                 6/6 (100%)                       6/6 (100%)          0.0068 (0.0000-0.0391)
   6.0         13            0                                 13/13 (100%)                       13/13 (100%)          0.0488 (0.0016-0.0601)
   6.5         41            1                                 36/41 (88%)                       41/41 (100%)          0.0638 (0.0000-0.0807)
   7.0         54            13                                41/54 (76%)                       45/54 (83%)          0.0184 (0.0046-0.0536)
   8.0         94            89                                4/94 (4%)                       14/94 (15%)          0.0370 (0.0241-0.2041)
```

Changed after a first run of the line layout: the exit criterion of the segment bound. With
"Lloyd ends anywhere below the trap" the bound came out near zero for many traps, because
Lloyd finds microscopic minima next to the trap; it is now "at least 10 % of the way down to
the best loss". The healed fractions do not depend on this criterion and were the same in
both runs.

---

## 7. Probe 8c: exponent and prefactor of a trap in the plane, and prediction of the schedule (`probe8c_arrhenius2d.py`, `probe8c_analyse.py`)

Fixed before the run (after probe 8b): the most frequent stuck solution of the line layout at
spacing 6, 6.5 and 7; constant alpha 0.3 (B from 16 to 192) and 0.8 (B from 48 to 512),
independent batches, and shuffled epochs at alpha = 0.8; 200 runs of 300 updates; event =
first update at which the centroids-per-blob vector is (1,1,1,1,1); the prediction formula.

```
line5 layout (five blobs on a line, lighter middle blob, k = 5, n = 6000): the most frequent stuck solution of Lloyd
constant-window measurements: rate = kappa * alpha * exp(-(W/2) * Lambda)   [W = (2-alpha) B / alpha]

D = 6.0: trap [2, 1, 0, 1, 1] (loss 2.09 x best), 20 of the 33 stuck Lloyd runs end exactly there
   alpha  sampling   B (exits out of 200 runs within 300 updates)
   0.3    indep.    16: 180  24: 185  32: 165  48: 155  64: 123  96: 105  128: 75  192: 61
   0.8    indep.    48: 200  64: 200  96: 199  128: 198  192: 192  256: 181  384: 168  512: 138
   0.8    epochs    48: 200  64: 200  96: 200  128: 198  192: 193  256: 183  384: 100  512: 24
   independent batches, both alpha:  Lambda = 0.0046 +- 0.0002, kappa = 0.026
      alpha = 0.3 alone: Lambda = 0.0043 +- 0.0003, kappa = 0.027;   alpha = 0.8 alone: Lambda = 0.0048 +- 0.0002, kappa = 0.025
   shuffled epochs (alpha = 0.8): Lambda = 0.0086 +- 0.0003 with the window W/rho (1.77 x the independent value); 0.0096 with the nominal window (2.00 x)
   upper bound from the straight segment (probe 8b, up to 8 stuck solutions): median 0.0259, range 0.0001-0.0266
   schedule of probe 8b (alpha0 = 0.81, B = 256, cosine, 575 updates; peak window 377 points, exponent at the peak (W0/2) Lambda = 0.86)
      healed, independent batches: predicted 82%   observed 94% (31/33)
      healed, shuffled epochs:     predicted 79% with W/rho, 48% with the measured epoch factor;   observed 64% (21/33)

D = 6.5: trap [1, 1, 0, 1, 2] (loss 2.43 x best), 18 of the 86 stuck Lloyd runs end exactly there
   alpha  sampling   B (exits out of 200 runs within 300 updates)
   0.3    indep.    16: 187  24: 175  32: 164  48: 173  64: 167  96: 153  128: 159  192: 167
   0.8    indep.    48: 198  64: 200  96: 198  128: 199  192: 197  256: 197  384: 198  512: 199
   0.8    epochs    48: 200  64: 200  96: 200  128: 199  192: 199  256: 200  384: 200  512: 200
   independent batches, both alpha:  Lambda = 0.0008 +- 0.0001, kappa = 0.024
      alpha = 0.3 alone: Lambda = 0.0009 +- 0.0002, kappa = 0.025;   alpha = 0.8 alone: Lambda = 0.0008 +- 0.0002, kappa = 0.023
   shuffled epochs (alpha = 0.8): Lambda = 0.0007 +- 0.0002 with the window W/rho (0.95 x the independent value); 0.0008 with the nominal window (1.10 x)
   upper bound from the straight segment (probe 8b, up to 8 stuck solutions): median 0.0334, range 0.0000-0.0707
   schedule of probe 8b (alpha0 = 0.81, B = 256, cosine, 575 updates; peak window 377 points, exponent at the peak (W0/2) Lambda = 0.15)
      healed, independent batches: predicted 99%   observed 92% (79/86)
      healed, shuffled epochs:     predicted 99% with W/rho, 99% with the measured epoch factor;   observed 70% (60/86)

D = 7.0: trap [1, 1, 0, 1, 2] (loss 2.66 x best), 16 of the 87 stuck Lloyd runs end exactly there
   alpha  sampling   B (exits out of 200 runs within 300 updates)
   0.3    indep.    16: 149  24: 123  32: 106  48: 56  64: 45  96: 18  128: 3  192: 0
   0.8    indep.    48: 198  64: 191  96: 172  128: 132  192: 81  256: 48  384: 8  512: 1
   0.8    epochs    48: 198  64: 194  96: 160  128: 124  192: 35  256: 4  384: 1  512: 0
   independent batches, both alpha:  Lambda = 0.0157 +- 0.0005, kappa = 0.027
      alpha = 0.3 alone: Lambda = 0.0129 +- 0.0008, kappa = 0.026;   alpha = 0.8 alone: Lambda = 0.0177 +- 0.0007, kappa = 0.028
   shuffled epochs (alpha = 0.8): Lambda = 0.0272 +- 0.0011 with the window W/rho (1.54 x the independent value); 0.0289 with the nominal window (1.63 x)
   upper bound from the straight segment (probe 8b, up to 8 stuck solutions): median 0.0577, range 0.0512-0.0678
   schedule of probe 8b (alpha0 = 0.81, B = 256, cosine, 575 updates; peak window 377 points, exponent at the peak (W0/2) Lambda = 2.96)
      healed, independent batches: predicted 14%   observed 5% (4/87)
      healed, shuffled epochs:     predicted 11% with W/rho, 2% with the measured epoch factor;   observed 0% (0/87)
```

---

## 8. Probe 8d: what revival does (`probe8d_revival.py`, `probe8d_analyse.py`)

Fixed before the run, with two predictions: (a) from the trap, revival heals when each of the
two centroids holds less than 10 % of the mean share, i.e. w < 0.025, and without revival
nothing heals at any w; (b) from the optimum, revival removes the only centroid of the small
blob when w < 0.0125 and the loss goes up.

```
two blobs 12 apart (sd 2 and 0.5), k = 8, n = 6000; EMA: B = 256, 25 epochs, alpha0 from the law, cosine, shuffled epochs
columns: number of runs with 0 / 1 / 2 centroids on the small blob after the final assignment step; median loss / best
   share w  points   share of one of two centroids / mean share   TRAP start (2 on the small blob)                         OPTIMUM start (1 on the small blob)
                                                                  with revival            without revival              with revival            without revival
   0.01     62       0.04                                         15/ 34/  0  loss 1.162   0/ 49/  0  loss 1.000       45/ 55/  0  loss 1.174   0/100/  0  loss 1.000
   0.02     124      0.08                                          0/ 95/  0  loss 1.001   0/  2/ 93  loss 1.132        0/100/  0  loss 1.001   0/100/  0  loss 1.001
   0.03     198      0.12                                          0/ 95/  0  loss 1.000   0/  6/ 89  loss 1.139        0/100/  0  loss 1.000   0/100/  0  loss 1.000
   0.05     297      0.20                                          0/ 97/  2  loss 1.000   0/  9/ 90  loss 1.131        0/100/  0  loss 1.000   0/100/  0  loss 1.000
   0.08     472      0.32                                          0/ 14/ 85  loss 1.138   0/  4/ 95  loss 1.138        0/100/  0  loss 1.000   0/100/  0  loss 1.000
   0.12     721      0.48                                          0/  1/ 98  loss 1.120   0/  0/ 99  loss 1.120        0/100/  0  loss 1.000   0/100/  0  loss 1.000
```

(b) held: 45 of 100 runs lose the small blob at w = 0.01, with a loss 17 % higher. (a) failed
in two ways: with revival, healing extends to w = 0.05 (shares 0.12 and 0.20 of the mean); and
at w = 0.01 the trap heals without revival in every run. For the trap at w = 0.01 only 49 of
the 100 starts had two centroids on the small blob after Lloyd and were kept. As for probe 8,
the table is from the rerun with the paper's split; the first run differed by at most two
runs in any cell.

---

## 9. Probes 9 and 9b: a mixture in R^32 with k = 1,024 (`at_scale/emeans_np.py`, `probe9_midscale.py`, `probe9b_revival_anatomy.py`)

`at_scale/emeans_np.py` is a single-run implementation of the update with switches for the
sampling (shuffled epochs, independent batches, full data), revival and its threshold, the
schedule and the finalisation, and a hook called at every revival. Its smoke test on data
set A showed that the noise-free variant fires almost no revival; the variants of probe 9
were fixed after that.

```

A: Zipf mixture of 2000 Gaussians, R^32; n = 100,000, k = 1024 (n/k = 98), 3 seeds; law for T = 5: B = 8192, alpha0 = 0.53
   variant                                                   train vs Lloyd-25   test vs Lloyd-25   after 20 more Lloyd epochs (train)   revivals   size cv   seconds
   Lloyd, 25 epochs                                           +0.00% (+0.00 to +0.00)    +0.00%             +0.00%                                   0     0.66      12.4
   Lloyd, 100 epochs                                          -0.03% (-0.04 to -0.02)    -0.02%             -0.00%                                   0     0.66      50.0
   e-means update, 5 epochs (shuffled epochs, revival 0.1)    -3.78% (-5.29 to -2.60)    -3.38%             -3.93%                                 139     0.65      1.5
     without revival                                          -0.08% (-0.95 to +0.73)    -0.21%             -0.18%                                   0     0.78      1.6
     independent batches                                      -3.25% (-4.61 to -1.77)    -2.64%             -4.53%                                 152     0.69      1.6
     revival threshold 0.03                                   -3.13% (-4.21 to -1.99)    -2.96%             -3.22%                                  86     0.69      1.5
     revival threshold 0.3                                    +0.97% (-1.01 to +2.75)    +0.84%             +0.35%                                 509     0.49      1.6
   no noise (full data at every update), revival 0.1          -0.08% (-0.33 to +0.10)    -0.06%             -0.14%                                   9     0.65      32.5
     no noise, no revival                                     +0.25% (-0.01 to +0.39)    +0.28%             +0.19%                                   0     0.66      31.6
     no noise, revival threshold 0.3                          +0.17% (-0.58 to +0.92)    +0.22%             -0.04%                                 188     0.55      32.5

B: one isotropic Gaussian, R^32; n = 100,000, k = 1024 (n/k = 98), 3 seeds; law for T = 5: B = 8192, alpha0 = 0.53
   variant                                                   train vs Lloyd-25   test vs Lloyd-25   after 20 more Lloyd epochs (train)   revivals   size cv   seconds
   Lloyd, 25 epochs                                           +0.00% (+0.00 to +0.00)    +0.00%             +0.00%                                   0     0.16      12.9
   Lloyd, 100 epochs                                          -0.15% (-0.18 to -0.12)    -0.00%             -0.04%                                   0     0.16      47.2
   e-means update, 5 epochs (shuffled epochs, revival 0.1)    -0.50% (-0.57 to -0.46)    -0.00%             -0.60%                                 247     0.10      1.4
     without revival                                          +0.66% (+0.55 to +0.85)    +0.71%             +0.42%                                   0     0.41      1.4
     independent batches                                      +0.72% (+0.62 to +0.78)    +0.05%             -0.41%                                 270     0.12      1.4
     revival threshold 0.03                                   -0.48% (-0.51 to -0.45)    -0.03%             -0.58%                                 223     0.10      1.3
     revival threshold 0.3                                    -0.49% (-0.56 to -0.44)    -0.04%             -0.58%                                 292     0.10      1.4
   no noise (full data at every update), revival 0.1          +0.08% (+0.03 to +0.15)    -0.09%             -0.06%                                  18     0.11      28.6
     no noise, no revival                                     +0.17% (+0.15 to +0.21)    -0.00%             +0.02%                                   0     0.16      28.1
     no noise, revival threshold 0.3                          +0.08% (+0.04 to +0.12)    -0.09%             -0.06%                                  29     0.11      30.5
```

Probe 9b (data set A, seed 0): at every revival, on the full data, the true share of the
deleted cluster, the exact increase of the loss if it were removed, and whether another
centroid is nearest to the same mixture component.

```
lloyd25          train 9.2586  components with a centroid 846  centroids sharing a component 243  revivals 0
em               train 8.7686  components with a centroid 883  centroids sharing a component 188  revivals 142
     deleted clusters: duplicates 70%; true mass / mean: median 0.06 (quartiles 0.02-0.15); cost of deletion (loss units, x1e-3): median 0.08, sum 0.224
     donors: mass / mean median 1.38; donors that share a component 27%; revivals in the first third of the updates 91%
em_norev         train 9.1707  components with a centroid 846  centroids sharing a component 248  revivals 0
em_tau0.3        train 9.1651  components with a centroid 808  centroids sharing a component 285  revivals 493
     deleted clusters: duplicates 42%; true mass / mean: median 0.24 (quartiles 0.16-0.33); cost of deletion (loss units, x1e-3): median 4.33, sum 2.159
     donors: mass / mean median 1.29; donors that share a component 29%; revivals in the first third of the updates 83%
em_full_tau0.3   train 9.2740  components with a centroid 811  centroids sharing a component 274  revivals 198
     deleted clusters: duplicates 38%; true mass / mean: median 0.23 (quartiles 0.19-0.27); cost of deletion (loss units, x1e-3): median 4.58, sum 0.733
     donors: mass / mean median 1.21; donors that share a component 28%; revivals in the first third of the updates 91%
```

("sum" is in loss units; the median is in units of 10^-3.)

---

## 10. Probes 10 and 10b: two centroids on one blob (`probe10_starvation.py`, `probe10b_threshold.py`)

Fixed before the run (after probe 9b), with the prediction that one centroid starves in high
dimension and not in low dimension, and never without noise.

```
one Gaussian blob, n0 = 2000, two centroids started on two of its points; 300 runs, 100 updates
   d     alpha  B     points/centroid/batch   lighter share: median   starved (<0.05)  |  Lloyd: median, starved  |  no noise (full data): median, starved
   2     0.5    8     4                       0.443                     0.0%           |  0.476, 0.0%            |  0.478, 0.0%
   2     0.5    16    8                       0.464                     0.0%           |  0.476, 0.0%            |  0.478, 0.0%
   2     0.5    64    32                      0.480                     0.0%           |  0.476, 0.0%            |  0.478, 0.0%
   2     0.2    8     4                       0.473                     0.0%           |  0.476, 0.0%            |  0.481, 0.0%
   2     0.2    16    8                       0.477                     0.0%           |  0.476, 0.0%            |  0.481, 0.0%
   2     0.2    64    32                      0.485                     0.0%           |  0.476, 0.0%            |  0.481, 0.0%
   8     0.5    8     4                       0.419                     0.0%           |  0.487, 0.0%            |  0.489, 0.0%
   8     0.5    16    8                       0.460                     0.0%           |  0.487, 0.0%            |  0.489, 0.0%
   8     0.5    64    32                      0.480                     0.0%           |  0.487, 0.0%            |  0.489, 0.0%
   8     0.2    8     4                       0.466                     0.0%           |  0.487, 0.0%            |  0.488, 0.0%
   8     0.2    16    8                       0.476                     0.0%           |  0.487, 0.0%            |  0.488, 0.0%
   8     0.2    64    32                      0.486                     0.0%           |  0.487, 0.0%            |  0.488, 0.0%
   32    0.5    8     4                       0.001                   100.0%           |  0.484, 0.0%            |  0.485, 0.0%
   32    0.5    16    8                       0.001                    80.0%           |  0.484, 0.0%            |  0.485, 0.0%
   32    0.5    64    32                      0.474                     3.7%           |  0.484, 0.0%            |  0.485, 0.0%
   32    0.2    8     4                       0.004                    58.3%           |  0.484, 0.0%            |  0.483, 0.0%
   32    0.2    16    8                       0.457                    18.7%           |  0.484, 0.0%            |  0.483, 0.0%
   32    0.2    64    32                      0.485                     1.7%           |  0.484, 0.0%            |  0.483, 0.0%
   128   0.5    8     4                       0.001                   100.0%           |  0.479, 0.0%            |  0.476, 0.0%
   128   0.5    16    8                       0.001                   100.0%           |  0.479, 0.0%            |  0.476, 0.0%
   128   0.5    64    32                      0.001                    70.0%           |  0.479, 0.0%            |  0.476, 0.0%
   128   0.2    8     4                       0.001                   100.0%           |  0.479, 0.0%            |  0.469, 0.0%
   128   0.2    16    8                       0.001                    97.0%           |  0.479, 0.0%            |  0.469, 0.0%
   128   0.2    64    32                      0.473                    13.7%           |  0.479, 0.0%            |  0.469, 0.0%
```

```
starved fraction (lighter share < 0.05) of two centroids on one blob; columns: batch size B
   isotropic                      d=16   eff.dim 16.0   alpha=0.35  4:  78%  8:  11%  16:   0%  32:   0%  64:   0%  128:   0%  256:   0%   | half-starvation at a window of 13 points per centroid = 0.78 x effective dimension
   isotropic                      d=16   eff.dim 16.0   alpha=0.1   4:  13%  8:   2%  16:   0%  32:   0%  64:   0%  128:   0%  256:   0%   | half-starvation at a window of nan points per centroid = nan x effective dimension
   isotropic                      d=32   eff.dim 32.0   alpha=0.35  4: 100%  8:  98%  16:  29%  32:   4%  64:   2%  128:   0%  256:   0%   | half-starvation at a window of 31 points per centroid = 0.95 x effective dimension
   isotropic                      d=32   eff.dim 32.0   alpha=0.1   4:  78%  8:  36%  16:   8%  32:   2%  64:   0%  128:   0%  256:   0%   | half-starvation at a window of 61 points per centroid = 1.90 x effective dimension
   isotropic                      d=64   eff.dim 64.0   alpha=0.35  4: 100%  8: 100%  16:  98%  32:  28%  64:   6%  128:   0%  256:   0%   | half-starvation at a window of 61 points per centroid = 0.95 x effective dimension
   isotropic                      d=64   eff.dim 64.0   alpha=0.1   4:  98%  8:  76%  16:  30%  32:   8%  64:   3%  128:   1%  256:   0%   | half-starvation at a window of 113 points per centroid = 1.76 x effective dimension
   isotropic                      d=128  eff.dim 128.0  alpha=0.35  4: 100%  8: 100%  16: 100%  32:  99%  64:  20%  128:   4%  256:   1%   | half-starvation at a window of 116 points per centroid = 0.91 x effective dimension
   isotropic                      d=128  eff.dim 128.0  alpha=0.1   4: 100%  8:  98%  16:  74%  32:  26%  64:   6%  128:   2%  256:   1%   | half-starvation at a window of 216 points per centroid = 1.69 x effective dimension
   8 strong directions in R^128   d=128  eff.dim 10.6   alpha=0.35  4:   6%  8:   0%  16:   0%  32:   0%  64:   0%  128:   0%  256:   0%   | half-starvation at a window of nan points per centroid = nan x effective dimension
   8 strong directions in R^128   d=128  eff.dim 10.6   alpha=0.1   4:   0%  8:   0%  16:   0%  32:   0%  64:   0%  128:   0%  256:   0%   | half-starvation at a window of nan points per centroid = nan x effective dimension
```

("nan" means that the starved fraction never crossed 1/2 over the batches tried.)

---

## 11. Reproduce

```
cd probes
python test_theory.py                                         # 1.5 min
python probe6_temperature.py && python probe6_analyse.py      # 7 min
python probe6c_arrhenius.py A && python probe6c_arrhenius.py B && python probe6c_analyse.py   # 6 min
python probe7_locality.py && python probe7_analyse.py         # 1.5 min (needs probe6_results.json)
python laws_window_table.py
python probe8_toys.py lloyd,em_T25,em_T25_norev,em_T25_iid_norev,em_T25_cold_norev,em_T5 main   # 4 min
python probe8_toys.py em_T25_full_norev full && python probe8_analyse.py                        # 14 min
python probe8b_reheat.py line5 && python probe8b_reheat.py square5 && python probe8b_analyse.py # 5 min
python probe8c_arrhenius2d.py && python probe8c_analyse.py    # 3 min
python probe8d_revival.py && python probe8d_analyse.py        # 4 min
python probe9_midscale.py A lloyd25,lloyd100,em,em_norev,em_iid,em_tau0.03,em_tau0.3            # 8 min
python probe9_midscale.py A em_full,em_full_norev,em_full_tau0.3                                # 7 min
python probe9_midscale.py B lloyd25,lloyd100,em,em_norev,em_iid,em_tau0.03,em_tau0.3,em_full,em_full_norev,em_full_tau0.3   # 14 min
python probe9_analyse.py && python probe9b_revival_anatomy.py # 3 min
python probe10_starvation.py && python probe10b_threshold.py  # 6 + 4 min
python make_figure_explaining.py                              # writes explaining_emeans.png next to the script
```

NumPy, SciPy and Matplotlib only. Times are for the 2-core sandbox. Seeds are in the scripts;
`probe10_starvation.py` was run twice and gave the same output.
