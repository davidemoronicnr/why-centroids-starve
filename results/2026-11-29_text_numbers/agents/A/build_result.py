import json, collections
OUT = '/tmp/claude-1000/-home-user-emeans-fm-tda/184f8733-b8a0-4774-bd2b-c3a9cd8ebd1b/scratchpad/textcheck/A/result.json'
E = []


def S(line, token, context, note=''):
    E.append(dict(line=line, token=token, context=context, **{'class': 'setting'}, source='', stored_value='',
                  single_rounding='', verdict='n/a', note=note))


def Q(line, token, context, note=''):
    E.append(dict(line=line, token=token, context=context, **{'class': 'quoted'}, source='', stored_value='',
                  single_rounding='', verdict='n/a', note=note))


def O(line, token, context, source, stored, rounding, verdict, note=''):
    E.append(dict(line=line, token=token, context=context, **{'class': 'output'}, source=source, stored_value=stored,
                  single_rounding=rounding, verdict=verdict, note=note))


SH = 'results/2026-11-22_sh_paper/runs.jsonl'
S1 = 'results/2026-11-21_s1_starvation/runs.jsonl'
S1B = 'results/2026-11-22_s1b_cold_start/runs.jsonl'
S3 = 'results/2026-11-22_s3_table/runs.jsonl'
D1 = 'results/2026-11-23_dgx_d1/runs.part*.jsonl'
D2 = 'results/2026-11-23_dgx_d2/runs*.jsonl'
D3 = 'results/2026-11-23_dgx_d3/runs.part*.jsonl'
DEC = 'results/2026-11-22_sh_decompose/runs.jsonl'
DIM = 'results/2026-11-22_s4_effective_dimension/deep.json'

# ---- 4.1 Protocol
S(516, '10^6', 'the first $10^6$ rows of Deep1B')
S(517, '96', '96 dimensions, with the e-means paper\'s test rows', 'data property')
S(517, '5{,}000', 'the e-means paper\'s 5,000 test rows')
S(518, '0.1', 'To assess differences of 0.1--0.3 % beyond those rows',
  'rationale for the auxiliary rows (order of magnitude of the differences studied); not a restatement of one stored value. '
  'Consistent with the HK/e-means differences reported later (0.12-0.14 held-out, 0.25-0.40 train).')
S(518, '0.3', 'To assess differences of 0.1--0.3 % beyond those rows', 'see 0.1 on the same line')
S(518, '5{,}000', 'beyond those 5,000 rows')
S(519, '100{,}000', 'evaluate on 100,000 further held-out rows of the same file')
S(520, 'two', 'uses two further sets of the same size')
S(520, '10^6', 'SPACEV-1M is the first $10^6$ rows')
S(521, '100', 'document embeddings ... in 100 dimensions', 'data property')
S(522, '8', 'stored as 8-bit integers', 'data property')
S(524, '100{,}000', 'held-out rows are 100,000 later rows of the same file')
S(525, '10^6', 'base set of $10^6$ SIFT descriptors')
S(525, '128', 'SIFT descriptors in 128 dimensions', 'data property')
S(526, '100{,}000', 'with its 100,000 learning vectors as held-out rows')
S(530, '10{,}000', 'the 10,000 rows immediately following the training prefix')
S(531, '1234', 'permuted with seed 1234 and divided equally', 'at_scale/deep_data.py')
S(532, '1{,}010{,}000', 'contains rows 1,010,000--1,109,999 of the same file')
S(532, '1{,}109{,}999', 'contains rows 1,010,000--1,109,999 of the same file')
S(534, '1{,}110{,}000', 'append rows starting at index 1,110,000',
  'D3 analysis header: "extra training rows from 1110000"')
S(539, '1.16.0', 'e-means GPU class in Faiss 1.16.0 in single precision', 'version')
O(546, '2.27', 'without revival the test error is 2.27 % above',
  'results/2026-11-21_s0_paper_row/runs.jsonl, arm bf16, per-seed 100*(test_norev/test_rev - 1), median over seeds 1-30 '
  '(analysis.txt prints +2.267)',
  '2.26749858045473 (bf16 arm); fp32 arm: 2.30028077694171', '2.27 (bf16); 2.30 (fp32)', 'AMBIGUOUS',
  'The value is the single rounding of the BF16 arm (the library default, the arm the S0 findings report). The sentence '
  'follows "We use the e-means GPU class ... in single precision"; the single-precision (FP32) arm of the same run gives '
  '+2.300 % (analysis.txt), i.e. 2.30. Ratio of medians bf16 +2.275 % (not used). Number is correct for BF16; the '
  'precision it is attached to by the text is not.')
S(547, '30', '(30 seeds)', '30 seeds per arm in runs.jsonl')
Q(547, '2.24', 'against the published 2.24 %',
  'e-means paper ablation; also printed as "paper +2.24 %" in results/2026-11-21_s0_paper_row/analysis.txt')
S(550, '16{,}384', '$k = 16,384$, $T = 3$')
S(550, '3', '$T = 3$ and the laws\' recipe')
S(551, 'ten', 'ten seeds, or five where stated')
S(551, 'five', 'ten seeds, or five where stated')
S(552, '25', 'Lloyd\'s algorithm at 25 iterations from the same starts')
O(553, '0.005', 'agrees with Faiss\'s k-means within 0.005 % in training error',
  'results/2026-11-22_baselines_cpu/runs.jsonl (faiss25) against results/2026-11-22_sh_paper/runs.jsonl (lloyd25), '
  'seeds 1-5, per-seed 100*(faiss/lloyd - 1) of train_mse (analysis P1: -0.001 (-0.005 to -0.000))',
  'largest |difference| 0.004681903013448174 (seed values -0.00116, -0.00007, -0.00009, -0.00100, -0.00468)',
  '0.005', 'MATCH', '"within" bound: max |d| = 0.00468 <= 0.005; single rounding of the largest is 0.005.')
S(557, '5', 'fewer than 5 % of the mean size', 'threshold chosen in advance')
S(558, '3', 'at most 3 rows here',
  'consequence of the threshold: 0.05 * 1e6/16384 = 3.05 rows, so a starved cluster holds at most 3 rows (correct)')
S(570, 'one', 'one Lloyd iteration from the starting rows')
S(581, '4', 'A laptop GPU (4 GB)')
S(581, '10^6', 'for $n = 10^6$')
S(581, 'three', 'on the three data sets')

# ---- Table 1 caption
S(589, '16{,}384', 'Table 1 caption: DEEP1M, k = 16,384')
S(589, '3', 'Table 1 caption: T = 3')
S(589, 'ten', 'Table 1 caption: ten seeds; medians over seeds', 'sh_paper, s1 and s1b runs have 10 seeds per variant')
S(590, '25', 'Lloyd\'s algorithm at 25 iterations from the same starts')
O(591, '0.36208', 'training error 0.36208', SH + ', variant lloyd25, median of train_mse over seeds 1-10',
  '0.3620765231861929', '0.36208', 'MATCH', 'analysis.txt prints 0.362077')
O(591, '0.38947', 'test error 0.38947 on the paper\'s rows', SH + ', variant lloyd25, median of test_mse over seeds 1-10',
  '0.3894719076778972', '0.38947', 'MATCH', 'analysis.txt prints 0.389472')
S(591, '5{,}000', 'on the paper\'s 5,000 rows')

# ---- Figure 1 (node label and caption)
S(648, '5', 'node label: first revival check (update 5)', 'revivals per_check start at update 5 in runs.jsonl')
S(651, 'ten', 'Fig. 1 caption: medians over ten seeds',
  'curves from sh_paper (10 seeds), s1b warm_lloyd (10 seeds), s1 full (10 seeds)')
S(651, '16{,}384', 'Fig. 1 caption: k = 16,384')
S(651, '3', 'Fig. 1 caption: T = 3')
S(652, '48', 'Fig. 1 caption: 48 updates', 'field updates = 48')
O(652, '22.6', 'The first update leaves 22.6 % of clusters below',
  SH + ', checkpoint u=1, median of starved over seeds 1-10 / 16384 (same for L_* and H_*)', '22.5677490234375', '22.6',
  'MATCH')
O(654, 'three', 'lets most recover within three updates',
  SH + ', H_norev checkpoints: u=1 22.568 %, u=2 4.596 %, u=3 0.555 %, u=4 0.116 %',
  'u=4: 0.115966796875 % of k (from 22.57 % at u=1)', 'n/a (qualitative)', 'MATCH',
  'Qualitative; holds (by update 2 already 80 % of the update-1 starved clusters have recovered).')

# ---- 4.2 text
O(660, '28.7', 'the published update leaves 28.7 % of the clusters starved',
  SH + ', L_norev, median final.starved / 16384 (counts 4623..4736, median 4695.5)', '28.6590576171875', '28.7', 'MATCH',
  'analysis prints 28.66')
O(661, '28.2', '(28.2 to 28.9 over the seeds)', SH + ', L_norev, min final.starved = 4623 / 16384', '28.216552734375',
  '28.2', 'MATCH')
O(661, '28.9', '(28.2 to 28.9 over the seeds)', SH + ', L_norev, max final.starved = 4736 / 16384', '28.90625', '28.9',
  'MATCH')
O(662, '0.45', 'full-data statistics, 0.45 % are starved',
  S1 + ', variant full, median final.starved / 16384', '0.4486083984375', '0.45', 'MATCH')
S(662, '25', 'as after 25 Lloyd iterations',
  'the comparison value (Lloyd 25 starved) is ' + SH + ' lloyd25 median 0.4486083984375 -> 0.45, also s1 lloyd25 0.4486 (consistent)')
S(667, '48', 'After the first of 48 updates')
O(667, '22.6', 'After the first of 48 updates 22.6 % of the clusters are starved',
  SH + ' / ' + S1B + ' epoch, checkpoint u=1 median', '22.5677490234375', '22.6', 'MATCH')
O(668, '71', '71 % of the clusters starved at the end were starved then',
  S1B + ', epoch, per_cluster pooled over 10 seeds: sum(starved_end_and_u1) / sum(starved_end) = 33174 / 46892',
  '70.74554294975688', '71', 'MATCH', 'analysis A2 prints 70.7')
O(670, 'four', 'Its mean is four',
  'derived: first-batch rows B / k = 65536 / 16384 (' + S1B + ' per_cluster.first_batch_rows = 65536)', '4.0', '4',
  'MATCH')
O(670, '13.6', '13.6 % of the centroids receive none',
  S1B + ', epoch, per_cluster.clusters[n_j=0] pooled: 22260 / 163840', '13.58642578125', '13.6', 'MATCH')
O(670, '16.8', 'and 16.8 % one', S1B + ', per_cluster.clusters[n_j=1] pooled: 27600 / 163840', '16.845703125', '16.8',
  'MATCH')
O(671, '83', 'Of these, 83 % and 71 % end starved',
  S1B + ', per_cluster pooled: starved_end[0] / clusters[0] = 18514 / 22260', '83.1716082659479', '83', 'MATCH')
O(671, '71', 'Of these, 83 % and 71 % end starved',
  S1B + ', per_cluster pooled: starved_end[1] / clusters[1] = 19669 / 27600', '71.26449275362319', '71', 'MATCH')
S(672, '2', 'For $n_j = 2, 3, 4$')
S(672, '3', 'For $n_j = 2, 3, 4$')
S(672, '4', 'For $n_j = 2, 3, 4$')
O(672, '28', 'the fractions are 28 %, 8 % and 1.4 %', S1B + ', per_cluster pooled: 6895 / 24944 (n_j = 2)',
  '27.641917896087236', '28', 'MATCH')
O(672, '8', 'the fractions are 28 %, 8 % and 1.4 %', S1B + ', per_cluster pooled: 1533 / 20279 (n_j = 3)',
  '7.5595443562305835', '8', 'MATCH')
O(672, '1.4', 'the fractions are 28 %, 8 % and 1.4 %', S1B + ', per_cluster pooled: 219 / 15718 (n_j = 4)',
  '1.393307036518641', '1.4', 'MATCH', 'analysis prints 1.4 (same precision); recomputed from counts')
S(672, '6', 'from $n_j = 6$ on')
O(673, '0.1', 'from n_j = 6 on at most 0.1 %',
  S1B + ', per_cluster pooled: max over n_j >= 6 of starved_end/clusters (n_j = 6: 9 / 9254; others 0)',
  '0.09725524097687487', '0.1', 'MATCH', 'bound holds (0.097 <= 0.1)')
S(673, '1', 'with 1, 2, 4, 8 and 16 rows per centroid per batch', 'B/k of batch_x0.25 (B = 16,384)')
S(674, '2', 'with 1, 2, 4, 8 and 16 rows per centroid per batch', 'batch_x0.5 (B = 32,768)')
S(674, '4', 'with 1, 2, 4, 8 and 16 rows per centroid per batch', 'epoch (B = 65,536)')
S(674, '8', 'with 1, 2, 4, 8 and 16 rows per centroid per batch', 'batch_x2 (B = 131,072)')
S(674, '16', 'with 1, 2, 4, 8 and 16 rows per centroid per batch', 'batch_x4 (B = 262,144)')
O(674, '12.0', 'the first update starves 12.0, 23.5, 22.6, 12.6 and 5.2 %',
  S1 + ', batch_x0.25, checkpoint u=1, median starved / 16384 over 10 seeds', '12.005615234375', '12.0', 'MATCH',
  'analysis prints 12.0 (same precision); recomputed')
O(674, '23.5', 'the first update starves 12.0, 23.5, 22.6, 12.6 and 5.2 %',
  S1 + ', batch_x0.5, checkpoint u=1 median', '23.486328125', '23.5', 'MATCH', 'recomputed (analysis prints 23.5)')
O(674, '22.6', 'the first update starves 12.0, 23.5, 22.6, 12.6 and 5.2 %',
  S1 + ', epoch, checkpoint u=1 median', '22.5677490234375', '22.6', 'MATCH')
O(674, '12.6', 'the first update starves 12.0, 23.5, 22.6, 12.6 and 5.2 %',
  S1 + ', batch_x2, checkpoint u=1 median', '12.58544921875', '12.6', 'MATCH', 'recomputed (analysis prints 12.6)')
O(675, '5.2', 'the first update starves ... 12.6 and 5.2 % of the clusters',
  S1 + ', batch_x4, checkpoint u=1 median', '5.1666259765625', '5.2', 'MATCH', 'recomputed (analysis prints 5.2)')
O(678, '8.7', 'the update still leaves 8.7 % of the clusters starved',
  S1B + ', warm_lloyd, median final.starved / 16384 over 10 seeds', '8.6669921875', '8.7', 'MATCH',
  'analysis prints 8.67')
O(678, 'a half', 'they accumulate over the first epoch and a half',
  S1B + ', warm_lloyd checkpoints (10-seed medians): u16 6.04, u24 8.77, u32 8.81, u48 8.67 %; 16 updates per epoch',
  'rise ends near update 24 = 1.5 epochs (+0.04 points to u32)', 'n/a (qualitative)', 'MATCH', 'qualitative')
S(680, '1', 'it falls below 1 % at an interpolated', 'criterion chosen in advance (W_c\')')
O(681, '55', 'peak-step window of 55 to 56 rows per centroid',
  S1B + ', 5-seed medians of wl_batch_* and warm_lloyd (seeds 1-5), linear interpolation of starved % against log window '
  'between 36.33 (1.532 %) and 72.67 (0.629 %); analysis prints W_c\' = 54.7 (batch path)',
  '54.65029964383679', '55', 'MATCH')
O(682, '56', 'peak-step window of 55 to 56 rows per centroid',
  S1B + ', alpha path (wl_alpha_*), same interpolation between 36.33 (1.575 %) and 72.67 (0.665 %); analysis prints 56.3',
  '56.30475621962287', '56', 'MATCH')
O(683, '31', 'Estimates of the participation ratio ... span 31 to 44',
  DIM + ', results.k16384_min200.plugin.median', '31.231151973602117', '31', 'MATCH',
  'Span as chosen by SOURCES.md (plug-in, clusters of 200+ rows). Note: deep.json also holds the plug-in on clusters of '
  '20+ rows, 23.38 (the estimator the registered S4 rule chose, shown biased low at these sizes by validation.json); it lies '
  'outside 31-44. All other stored estimates (gauss/ustat, k = 4,096 and 1,024) lie within 31.2-43.6.')
O(683, '44', 'span 31 to 44', DIM + ', results.k16384_min20.ustat.median', '43.56403027999334', '44', 'MATCH')
O(684, '1.3', 'the corresponding window is about 1.3 to 1.8 D',
  'derived: min W_c\' / max D = 54.65029964383679 / 43.56403027999334 (derived_numbers.txt prints 1.25)',
  '1.2544821792793306', '1.3', 'MATCH',
  'derived_numbers.txt prints "1.25" (a half at the printed precision); recomputed at full precision: 1.25448 -> 1.3.')
O(685, '1.8', 'about 1.3 to 1.8 D', 'derived: max W_c\' / min D = 56.30475621962287 / 31.231151973602117',
  '1.8028395579904966', '1.8', 'MATCH', 'derived_numbers.txt prints 1.80')
O(688, '4.9', 'the same sweep never goes below 4.9 %',
  S1 + ', smallest end-starvation median over the cold-start sweep: batch_x4, median final.starved / 16384 over 10 seeds',
  '4.8980712890625', '4.9', 'MATCH',
  'analysis prints 4.90. Strictly the minimum (4.898) is a hair below 4.9; as a one-decimal statement it is the single rounding.')
O(689, '18', 'The recipe\'s own window at the peak step is 18 rows per centroid',
  SH + ' field window_per_cluster_peak (derived_numbers.txt: 18.2)', '18.16687768790929', '18', 'MATCH')

# ---- Figure 2 node and caption
O(712, '31', 'node label: $D$ of the clusters (31--44)', DIM + ', k16384_min200.plugin.median', '31.231151973602117',
  '31', 'MATCH', 'label inside tikzpicture (not a coordinate); included for completeness')
O(712, '44', 'node label: $D$ of the clusters (31--44)', DIM + ', k16384_min20.ustat.median', '43.56403027999334', '44',
  'MATCH', 'label inside tikzpicture')
E.append(dict(line=725, token='five', context='Fig. 2 caption: (medians over five seeds; ten at the recipe',
              **{'class': 'setting'}, source=S1 + ' (cold-start sweep) and ' + S1B + ' (no-cold-start sweep)',
              stored_value='cold-start sweep: 10 seeds per point; no-cold-start sweep: 5 seeds (1-5) per point',
              single_rounding='', verdict='MISMATCH',
              note='The cold-start curves are medians over TEN seeds at every point (s1 sweep variants have 10 seeds; the '
                   'plotted 54.67, 40.48, 23.46, 21.92, 59.39, 46.55, 13.18, 4.90 are the 10-seed medians; the 5-seed '
                   'medians would be 54.82, 40.53, 23.64, 22.27, 59.38, 46.77, 13.20, 4.94). Only the no-cold-start curves '
                   'are over five seeds.'))
E.append(dict(line=725, token='ten', context='Fig. 2 caption: ten at the recipe, which is at 18.2',
              **{'class': 'setting'}, source=S1B + ', warm_lloyd', stored_value='plotted 8.65 = median over seeds 1-5 '
              '(8.65478515625); the ten-seed median is 8.6669921875 (8.67)', single_rounding='', verdict='MISMATCH',
              note='For the no-cold-start curves the recipe point (8.65) is the FIVE-seed median, not ten; for the '
                   'cold-start curves every point (not only the recipe) is ten seeds. The caption\'s seed description is '
                   'inverted/incorrect; the plotted values themselves are correct for 10 (cold start) and 5 (no cold start) '
                   'seeds. W_c\' (55-56) is computed from the 5-seed points.'))
O(725, '18.2', 'ten at the recipe, which is at 18.2', SH + ' / ' + S1 + ' field window_per_cluster_peak',
  '18.16687768790929', '18.2', 'MATCH')
S(726, '1', 'starvation falls below 1 % (dashed line)')
O(726, '55', 'at an interpolated 55--56 rows', 'as line 681', '54.65029964383679', '55', 'MATCH')
O(726, '56', 'at an interpolated 55--56 rows', 'as line 682', '56.30475621962287', '56', 'MATCH')

# ---- Table 2 caption and header
S(737, '16{,}384', 'Table 2 caption: DEEP1M, k = 16,384')
S(737, 'five', 'Table 2 caption: five seeds', 's3_table: 5 seeds per cell')
S(737, '25', 'relative to Lloyd\'s algorithm at 25 iterations')
S(738, 'three', 'for three and five epochs')
S(738, 'five', 'for three and five epochs')
S(742, '3', 'Table 2 header $T = 3$', 'table header, included for completeness')
S(742, '5', 'Table 2 header $T = 5$', 'table header, included for completeness')

# ---- 4.3 text
O(760, '188', 'With full-data statistics revival fires 188 times',
  S3 + ', full_rev, median revivals.total (T=3: 179,180,188,210,226; T=5: 180,181,188,209,224)', '188 (T=3), 188 (T=5)',
  '188', 'MATCH')
O(761, '0.77', '0.77 % ($T=3$) ... above e-means in training error',
  S3 + ', T=3, per-seed 100*(full_rev/mb_rev - 1) of train_mse, median over seeds 1-5 (analysis "Kill T = 3": +0.769)',
  '0.769308103792743', '0.77', 'MATCH')
S(761, '3', '($T=3$)')
O(761, '1.19', 'and 1.19 % ($T=5$) above e-means in training error',
  S3 + ', T=5, per-seed 100*(full_rev/mb_rev - 1) of train_mse, median (analysis "Kill T = 5": +1.186)',
  '1.1862612263827899', '1.19', 'MATCH')
S(761, '5', '($T=5$)')
E.append(dict(line=766, token='a third', context='e-means gains at least as much with a third of the revivals',
              **{'class': 'output'}, source=S3 + ', median revivals.total of wl_rev over mb_rev',
              stored_value='T=3: 2466 / 6875 = 0.3586909090909091; T=5: 3148 / 7492 = 0.4201815269620929',
              single_rounding='36 % (T=3); 42 % (T=5)', verdict='AMBIGUOUS',
              note='"a third" is loose for 35.9 % at T=3 and does not describe T=5 (42.0 %); the sentence does not name T. '
                   'Also "gains at least as much" holds at T=3 (train -0.468 vs -0.394, test -0.448 vs -0.421) and in train '
                   'at T=5 (-1.066 vs -1.027), but not on the test rows at T=5 (-0.652 vs -0.738).'))
S(767, '20', '20 further Lloyd iterations bring them below Lloyd',
  'claim checked: ' + S3 + ' iid_rev train_mse_after20 vs lloyd25 after20: T=3 -0.512 % (-0.529 to -0.498), T=5 -0.784 %; below in every seed')
S(768, '45', 'below Lloyd at 45 iterations', '25 + 20')
O(774, '468', 'gives 468 for Lloyd',
  SH + ', lloyd25, median of audit.r_P over 10 seeds (values 450,455,460,464,468,469,476,481,482,509)', '468.5',
  '469 (round half up) / 468 (round half to even)', 'AMBIGUOUS',
  'Median of ten integers is exactly 468.5. analysis.txt prints 468 (Python :.0f, half to even). Conventional single '
  'rounding (half up) gives 469. Not a double rounding, but a tie broken downward.')
O(774, '268', '268 for e-means', SH + ', L_rev, median audit.r_P (238,262,262,263,265,271,271,272,274,274)', '268.0',
  '268', 'MATCH')
O(774, '100', 'and 100 for HK', SH + ', H_rev and H_norev, median audit.r_P', '100.0 (both arms)', '100', 'MATCH')
S(775, '3', 'at $T=3$')
S(775, 'ten', '(ten seeds)', 'sh_paper: 10 seeds')
Q(775, '282', 'their report gives 282 for e-means', 'PISCES report (SOURCES.md); consistent with bibliography/RELATED_WORK.md line 101')
Q(775, '45', 'and 45 for PISCES', 'PISCES report (SOURCES.md); consistent with bibliography/RELATED_WORK.md line 101')

# ---- 4.4 text
O(784, '22.6', 'and leaves 22.6 % of the clusters starved', SH + ', checkpoint u=1 median (all arms)',
  '22.5677490234375', '22.6', 'MATCH')
O(785, '4.6', 'Under HK 4.6, 0.56, 0.12 and 0.02 % remain', SH + ', H_norev, checkpoint u=2 median starved / 16384',
  '4.595947265625', '4.6', 'MATCH')
O(785, '0.56', 'Under HK 4.6, 0.56, 0.12 and 0.02 % remain', SH + ', H_norev, checkpoint u=3 median',
  '0.555419921875', '0.56', 'MATCH')
O(785, '0.12', 'Under HK 4.6, 0.56, 0.12 and 0.02 % remain', SH + ', H_norev, checkpoint u=4 median',
  '0.115966796875', '0.12', 'MATCH')
O(785, '0.02', 'Under HK 4.6, 0.56, 0.12 and 0.02 % remain', SH + ', H_norev, checkpoint u=6 median',
  '0.018310546875', '0.02', 'MATCH', 'H_rev at u=6: 0.0152587890625, also 0.02')
S(785, '2', 'after updates 2, 3, 4 and 6')
S(785, '3', 'after updates 2, 3, 4 and 6')
S(785, '4', 'after updates 2, 3, 4 and 6')
S(785, '6', 'after updates 2, 3, 4 and 6')
O(786, 'none', 'and none at the end, without any revival', SH + ', H_norev, final.starved', 'median 0 (counts 0 in nine seeds, 1 in seed 8)',
  '0', 'MATCH', 'Median is 0 (as Table 1 and Fig. 1). Seed 8 ends with 1 starved cluster, so "none" holds for the median, not for every seed.')
O(787, '14', 'With revival enabled it fires 14 times per run',
  SH + ', H_rev, median revivals.total (10,10,12,12,13,14,16,17,18,18)', '13.5', '14', 'MATCH',
  'A tie (13.5): half up and half to even both give 14.')
O(787, '6{,}877', 'instead of 6,877', SH + ', L_rev, median revivals.total', '6877.0', '6877', 'MATCH')
O(788, '+0.001', 'changes the training error of HK by +0.001 %',
  SH + ', per-seed 100*(H_norev/H_rev - 1) of train_mse, median over 10 seeds (analysis prediction 3)',
  '0.001230263533447129', '+0.001', 'MATCH')
O(788, '-0.010', '($-0.010$ to $+0.011$)', SH + ', same per-seed differences, min', '-0.009830202129801346', '-0.010',
  'MATCH')
O(788, '+0.011', '($-0.010$ to $+0.011$)', SH + ', same per-seed differences, max', '0.010951989647867144', '+0.011',
  'MATCH')
O(788, '+3.0', 'against +3.0 % for NC', SH + ', per-seed 100*(L_norev/L_rev - 1) of train_mse, median (prediction 3: 3.012)',
  '3.0118626971667783', '+3.0', 'MATCH')
O(790, '0.33', 'by 0.33 % in training error', SH + ', per-seed 100*(H_rev/L_rev - 1) of train_mse, median (prediction 5)',
  '-0.3289092442596009', '0.33', 'MATCH', 'HK here is the arm with revival (H_rev), as in SOURCES.md (prediction 5)')
O(790, '0.31', '(0.31 to 0.37)', SH + ', same, smallest magnitude (max)', '-0.3055298161294684', '0.31', 'MATCH')
O(790, '0.37', '(0.31 to 0.37)', SH + ', same, largest magnitude (min)', '-0.36681084574056166', '0.37', 'MATCH')
O(791, '0.14', 'by 0.14 % on the paper\'s test rows', SH + ', per-seed 100*(H_rev/L_rev - 1) of test_mse, median',
  '-0.14166016797285685', '0.14', 'MATCH')
O(791, '0.03', '(0.03 to 0.36)', SH + ', same, max', '-0.03143396883567018', '0.03', 'MATCH')
O(791, '0.36', '(0.03 to 0.36)', SH + ', same, min', '-0.3555081702786511', '0.36', 'MATCH',
  'analysis prints -0.356; full value 0.35551 -> 0.36')
O(792, '0.12', 'by 0.12 % on the auxiliary rows',
  DEC + ', per-seed 100*(H_norev/L_rev - 1) of test_mse_aux, median over 10 seeds', '-0.12010732965999082', '0.12',
  'MATCH')
O(792, '0.05', '(0.05 to 0.17)', DEC + ', same, max', '-0.04585349746402123', '0.05', 'MATCH')
O(792, '0.17', '(0.05 to 0.17)', DEC + ', same, min', '-0.16787407364386997', '0.17', 'MATCH')
S(792, '25', 'Against Lloyd at 25 iterations')
O(793, '0.71', 'it gains 0.71 % in training error', SH + ', per-seed 100*(H/lloyd25 - 1) of train_mse, median',
  'H_rev -0.7125001616865745; H_norev -0.7117501411879668', '0.71', 'MATCH', 'both HK arms give 0.71')
O(793, '0.38', 'where e-means gains 0.38 %', SH + ', per-seed 100*(L_rev/lloyd25 - 1) of train_mse, median',
  '-0.38389670224514005', '0.38', 'MATCH')
S(793, 'five', 'At five epochs')
O(794, '0.25', '0.25 % below e-means in training error',
  S3 + ', T=5, per-seed 100*(H_rev/mb_rev - 1) of train_mse, median (prediction 6: -0.248)', '-0.24756079395357178',
  '0.25', 'MATCH')
O(794, '0.12', 'and 0.12 % on the test rows',
  S3 + ', T=5, per-seed 100*(H_rev/mb_rev - 1) of test_mse, median (prediction 6 prints -0.115)', '-0.1150157971084198',
  '0.12', 'MATCH',
  'The printed source (-0.115) ends in a half; recomputed: per-seed values -0.1722, -0.1630, -0.1150158, +0.1554, '
  '+0.1672; median -0.1150158 -> 0.12. Note: two of five seeds are positive (HK above e-means on the test rows).')

# ---- Replication and scale
S(796, 'five', 'from the laptop\'s starts (five seeds)', 'D1 meta: seeds 1-5')
O(797, '28.68', 'NC without revival starves 28.68 % of the clusters',
  D1 + ', L_norev, measure full, median final.starved / 16384 (counts 4621,4680,4699,4745,4780)', '28.680419921875',
  '28.68', 'MATCH', 'analysis prints 28.68 (same precision); recomputed')
O(797, 'none', 'and HK none', D1 + ', H_norev, final.starved', '0 in all five seeds', '0', 'MATCH')
O(798, '0.013', 'every median training error is within 0.013 % of the laptop\'s',
  D1 + ' against ' + DEC + ' (lloyd25, L_rev, H_norev) and ' + SH + ' (L_norev, H_rev): ratio of medians of train_mse '
  'over common seeds, as dgx_scale_analyse.py R3', 'largest |d| = 0.012829153606341848 (L_rev); others -0.00019, '
  '-0.00292, +0.00228, +0.00483', '0.013', 'MATCH')
O(799, '0.11', 'their error differs by 0.11 % between the machines',
  D1 + ' H_norev vs ' + DEC + ' H_norev, ratio of medians of test_mse_paper (R3: +0.109)', '0.10921364328635441', '0.11',
  'MATCH')
S(799, '0.1', 'above the 0.1 % we had set as tolerance', 'R3 tolerance on test error, dgx_scale_analyse.py')
O(800, '0.003', 'the error on the auxiliary rows differs by 0.003 %',
  D1 + ' H_norev vs ' + DEC + ' H_norev, ratio of medians of test_mse_aux (R3 prints +0.003)', '0.0029616307356095106',
  '0.003', 'MATCH', 'analysis prints the same precision; recomputed')
S(802, 'fourfold', 'in approximately fourfold steps', 'k x4 exactly; n 1,000,000 -> 3,997,696 -> 15,990,784')
S(802, 'twice', 'in approximately fourfold steps, twice')
S(802, '61', 'at about 61 rows per cluster', 'n/k = 61.035, 61.0, 61.0 (meta.json)')
O(804, '28.7', 'The starved fraction without revival rises slowly, from 28.7 to 31.0 %',
  D1 + ', L_norev median final.starved / 16384', '28.680419921875', '28.7', 'MATCH')
O(804, '31.0', 'from 28.7 to 31.0 %',
  D3 + ', L_norev, median final.starved / 262144 over seeds 1-3 (counts 81102, 81130, 81200; median 81130)',
  '30.948638916015625', '30.9', 'MISMATCH',
  'Rounded twice: the analysis (dgx_d3 and dgx_across_k) and Table 3 print 30.95, which was rounded again to 31.0. '
  'Single rounding of 30.9486 is 30.9.')
O(804, 'three', 'Under HK at most three clusters of 262,144 starve',
  D3 + ', H_norev final.starved (derived_numbers.txt)', '0, 2, 3', '3', 'MATCH')
S(804, '262{,}144', 'at most three clusters of 262,144 starve')
O(805, '0.39', 'The gain of e-means over Lloyd\'s algorithm stays at 0.39 %',
  'D1, D2, D3 runs: per-seed 100*(L_rev/lloyd25 - 1) of train_mse, median',
  '-0.3871195673020189 (k=16,384); -0.39324296620401045 (65,536); -0.3891373821500732 (262,144)', '0.39 at each k',
  'MATCH')
O(806, '0.33', 'stays below e-means, by 0.33 to 0.40 % in training error',
  D1 + ', per-seed 100*(H_norev/L_rev - 1) of train_mse, median', '-0.3287302273277115', '0.33', 'MATCH')
O(806, '0.40', 'by 0.33 to 0.40 % in training error', D3 + ', same statistic', '-0.4040578584479704', '0.40', 'MATCH',
  'D2: -0.36006841034578185 (inside the range)')
O(806, '0.11', 'and 0.11 to 0.13 % on the auxiliary rows', D2 + ', per-seed 100*(H_norev/L_rev - 1) of test_mse_aux, median',
  '-0.10729883946729579', '0.11', 'MATCH')
O(806, '0.13', 'and 0.11 to 0.13 % on the auxiliary rows', D1 + ', same statistic', '-0.13323473362281124', '0.13',
  'MATCH', 'D3: -0.12278594583371438 (inside the range)')
S(806, 'four', 'The four predictions registered for each step held',
  'L1-L4 HOLD in results/2026-11-23_dgx_d2/analysis.txt and results/2026-11-23_dgx_d3/analysis.txt')
S(808, '262{,}144', 'at $k = 262,144$')
O(808, '89', '89 % of the clusters revived at the first check had received at most one row',
  D3 + ', L_rev, revivals.first_check_nj_le1 per seed (derived_numbers.txt prints 0.890, 0.891, 0.892)',
  '0.890037560364872, 0.8910016451682126, 0.8917714790793231', '89 (each seed)', 'MATCH')
S(808, 'one', 'had received at most one row in the first batch', 'criterion n_j <= 1')

# ---- Table 3 caption
S(813, '61', 'Table 3 caption: approximately 61 per cluster', 'n/k = 61.035, 61.0, 61.0')
S(813, '3', 'Table 3 caption: $T = 3$')
S(813, 'five', 'Table 3 caption: five seeds', 'D1 and D2: seeds 1-5')
S(814, 'three', 'three at the largest size', 'D3: seeds 1-3')
S(815, '25', 'against Lloyd\'s algorithm at 25 iterations')

json.dump(E, open(OUT, 'w'), indent=1, ensure_ascii=False)
c = collections.Counter((e['class'], e['verdict']) for e in E)
print(len(E)); [print(k, v) for k, v in sorted(c.items())]
