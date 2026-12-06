import json, statistics as st, numpy as np
R='./results'
K=16384
def load(f): return [json.loads(l) for l in open('%s/%s/runs.jsonl'%(R,f))]
rows=load('2026-11-22_sh_decompose')
by={}
for r in rows: by[(r['variant'],r['seed'])]=r
def seeds(v): return sorted(s for (w,s) in by if w==v)
def common(*vs): return sorted(set.intersection(*[set(seeds(v)) for v in vs]))
def rel(a,b,key,ss): return [100*(by[(a,s)][key]/by[(b,s)][key]-1) for s in ss]
def ck(a,u):
    return st.median([100*next(c['starved'] for c in by[(a,s)]['checkpoints'] if c['u']==u)/K for s in seeds(a)])
for a in ('H_norev','H_cnt_norev','H_until5_norev','H_until16_norev','L_rev','H_hm_norev','H_hm_rev'):
    print(a, seeds(a), 'u4 %.6f'%ck(a,4), 'end starved med %.6f'%(100*st.median([by[(a,s)]['final']['starved'] for s in seeds(a)])/K), [by[(a,s)]['final']['starved'] for s in seeds(a)])
ss=common('H_cnt_norev','H_norev')
for key in ('train_mse','test_mse_paper','test_mse_aux'):
    d=rel('H_cnt_norev','H_norev',key,ss)
    print('cnt vs H',key,ss,'med %.6f min %.6f max %.6f'%(st.median(d),min(d),max(d)),['%.6f'%x for x in d])
for a in ('H_until5_norev','H_until16_norev','H_until5_rev'):
    ss=common(a,'L_rev','H_norev')
    sh=[(by[('L_rev',s)]['train_mse']-by[(a,s)]['train_mse'])/(by[('L_rev',s)]['train_mse']-by[('H_norev',s)]['train_mse']) for s in ss]
    print('DR3',a,'median %.6f'%st.median(sh),'min %.6f max %.6f'%(min(sh),max(sh)))
    for key in ('train_mse','test_mse_paper','test_mse_aux'):
        d=rel(a,'L_rev',key,ss); print('   vs L_rev',key,'med %.6f'%st.median(d), 'all>0', all(x>0 for x in d))
def G(a):
    ss=common(a,'lloyd25')
    return st.median([(by[('lloyd25',s)]['train_mse']-by[(a,s)]['train_mse'])/by[('lloyd25',s)]['train_mse'] for s in ss])
for a in ('Hartigan25','Hartigan3','H_norev','L_rev','H_hm_rev','H_until16_norev','H_cnt_norev'):
    ss=common(a,'lloyd25')
    for key in ('train_mse','test_mse_aux'):
        d=rel(a,'lloyd25',key,ss)
        print(a,'vs lloyd25',key,len(ss),'med %.6f min %.6f max %.6f'%(st.median(d),min(d),max(d)))
print('G ratio Hartigan3/H_norev %.6f'%(G('Hartigan3')/G('H_norev')))
# ratio with medians of differences as printed
# wall clock
for a in ('L_rev','H_norev','L_rev_lib'):
    tpu=[by[(a,s)].get('time_per_update_median_s') for s in seeds(a)]
    print(a,'ms/upd median %.4f'%(1000*np.median(tpu)))
tl=1000*np.median([by[('L_rev',s)]['time_per_update_median_s'] for s in seeds('L_rev')])
th=1000*np.median([by[('H_norev',s)]['time_per_update_median_s'] for s in seeds('H_norev')])
tb=1000*np.median([by[('L_rev_lib',s)]['time_per_update_median_s'] for s in seeds('L_rev_lib')])
print('H/L %.6f  L/lib %.6f'%(th/tl, tl/tb))
# repeatability: sh_decompose L_rev vs sh_paper L_rev
shp={}
for r in load('2026-11-22_sh_paper'): shp[(r['variant'],r['seed'])]=r
dt=[100*(by[('L_rev',s)]['train_mse']/shp[('L_rev',s)]['train_mse']-1) for s in range(1,11)]
de=[100*(by[('L_rev',s)]['test_mse_paper']/shp[('L_rev',s)]['test_mse']-1) for s in range(1,11)]
print('repeat max|train| %.6f max|test| %.6f'%(max(map(abs,dt)),max(map(abs,de))))
# s1b warm_lloyd
s1b=load('2026-11-22_s1b_cold_start')
v=[100*r['final']['starved']/K for r in s1b if r['variant']=='warm_lloyd']
print('warm_lloyd n',len(v),'median %.6f'%st.median(v))
