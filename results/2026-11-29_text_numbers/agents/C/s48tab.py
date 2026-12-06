import json, numpy as np
f='./results/2026-11-23_sn_negative/runs.jsonl'
runs=[json.loads(l) for l in open(f)]
by={}
for r in runs:
    key=(r['dataset'],r['k'],r.get('arm',r.get('variant')),r['seed'])
    assert key not in by; by[key]=r
configs=sorted({(r['dataset'],r['k']) for r in runs})
def seeds(ds,k,a): return sorted(s for (d,kk,aa,s) in by if d==ds and kk==k and aa==a)
def paired(ds,k,a,b,key):
    ss=sorted(set(seeds(ds,k,a))&set(seeds(ds,k,b)))
    return np.array([100*(by[(ds,k,a,s)][key]/by[(ds,k,b,s)][key]-1) for s in ss])
for ds,k in configs:
    print('==',ds,k)
    d=by[(ds,k,'lloyd25',1)].get('dimension',{})
    print('  D plugin ge200', d.get('ge200',{}).get('plugin'))
    ss=sorted(set(seeds(ds,k,'L_norev'))&set(seeds(ds,k,'lloyd25')))
    exl=[by[(ds,k,'L_norev',s)]['final']['starved']-by[(ds,k,'lloyd25',s)]['final']['starved'] for s in ss]
    print('  excess per seed',exl,'median %',repr(100*np.median(exl)/k))
    for a in ('L_rev','L_norev','H_rev','H_norev'):
        x=paired(ds,k,a,'lloyd25','test_mse_test')
        tl_ratio=100*(np.median([by[(ds,k,a,s)]['test_mse_test'] for s in seeds(ds,k,a)])/np.median([by[(ds,k,'lloyd25',s)]['test_mse_test'] for s in seeds(ds,k,'lloyd25')])-1)
        print('  %-8s vs lloyd test: median %r (min %r max %r) ratio-of-medians %r'%(a,float(np.median(x)),x.min(),x.max(),tl_ratio))
    x=paired(ds,k,'H_norev','L_norev','test_mse_test')
    print('  H_norev vs L_norev test median %r min %r max %r'%(float(np.median(x)),x.min(),x.max()))
    x=paired(ds,k,'L_norev','L_rev','test_mse_test')
    print('  L_norev vs L_rev test median %r'%float(np.median(x)))
