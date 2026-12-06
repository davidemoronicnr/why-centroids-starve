import json, statistics as st
R='./results'
def load(f): return [json.loads(l) for l in open('%s/%s/runs.jsonl'%(R,f))]
def arm(rows,name,field='variant',seeds=(1,2,3,4,5)):
    out={}
    for r in rows:
        if r.get(field)==name and r['seed'] in seeds:
            assert r['seed'] not in out; out[r['seed']]=r
    assert sorted(out)==list(seeds),(name,sorted(out))
    return out
def pct(a,b): return 100.0*(a/b-1.0)
TR,TE,AU='train_mse','test_mse_paper','test_mse_aux'
def paired(A,B,key,seeds=(1,2,3,4,5)):
    d=[pct(A[s][key],B[s][key]) for s in seeds]
    return st.median(d),min(d),max(d),d
cr=load('2026-11-24_cost_revival'); dec=load('2026-11-22_sh_decompose'); shp=load('2026-11-22_sh_paper'); bas=load('2026-11-22_baselines_cpu'); bas2=load('2026-11-22_baselines_cpu_seeds6-10')
C={a:arm(cr,a) for a in ('C_cost','C_mass','C_none','R_mass','R_none')}
lloyd,hk,hcnt=arm(dec,'lloyd25'),arm(dec,'H_norev'),arm(dec,'H_cnt_norev')
[r.setdefault('test_mse_paper',r.get('test_mse')) for r in shp]
lnorev=arm(shp,'L_norev'); hk_shp=arm(shp,'H_norev'); hk_shp10=arm(shp,'H_norev',seeds=tuple(range(1,11)))
faiss,pisces,emeans,hmeans=(arm(bas,m,'method') for m in ('faiss25','pisces','emeans_cpu','hmeans'))
pis10={**pisces, **arm(bas2,'pisces','method',seeds=(6,7,8,9,10))}
em10={**emeans, **arm(bas2,'emeans_cpu','method',seeds=(6,7,8,9,10))}
def show(label,A,B,keys=(TR,TE,AU),seeds=(1,2,3,4,5)):
    for k in keys:
        m,lo,hi,d=paired(A,B,k,seeds)
        print('%-40s %-15s median %r  min %r  max %r  n_below0 %d/%d'%(label,k,m,lo,hi,sum(x<0 for x in d),len(d)))
show('pisces vs emeans_cpu',pisces,emeans)
show('pisces vs H_norev(sh_paper)',pisces,hk_shp,keys=(TR,TE))
show('pisces vs H_norev(sh_decompose)',pisces,hk)
show('pisces vs H_norev(sh_paper) 10',pis10,hk_shp10,keys=(TR,TE),seeds=tuple(range(1,11)))
show('C_none vs R_none',C['C_none'],C['R_none'],keys=(TR,))
print('max |C_none/R_none-1| train', max(abs(C['C_none'][s][TR]/C['R_none'][s][TR]-1) for s in range(1,6)))
show('C_none vs L_norev',C['C_none'],lnorev,keys=(TR,))
print('max |C_none vs L_norev| train %', max(abs(pct(C['C_none'][s][TR],lnorev[s][TR])) for s in range(1,6)))
for a in C:
    sv=[C[a][s]['final']['starved'] for s in range(1,6)]
    rv=[C[a][s]['revivals'] for s in range(1,6)]
    print(a,'starved',sv,'median',st.median(sv),'pct',100*st.median(sv)/16384,'revivals',rv,'median',st.median(rv))
show('C_cost vs lloyd25',C['C_cost'],lloyd)
show('C_cost vs H_norev(dec)',C['C_cost'],hk)
show('C_cost vs H_norev(shp)',C['C_cost'],hk_shp,keys=(TR,TE))
show('C_cost vs pisces',C['C_cost'],pisces)
show('C_cost vs R_mass',C['C_cost'],C['R_mass'])
show('C_mass vs R_mass',C['C_mass'],C['R_mass'])
show('hcnt vs C_cost',hcnt,C['C_cost'])
show('C_cost vs hcnt',C['C_cost'],hcnt)
print('hcnt starved',[hcnt[s]['final']['starved'] for s in range(1,6)])
# Table 6 h-means lowest train etc
def med(A,k,seeds=(1,2,3,4,5)): return st.median(A[s][k] for s in seeds)
for lab,A in [('emeans',emeans),('pisces',pisces),('hmeans',hmeans),('C_cost',C['C_cost'])]:
    print(lab,[pct(med(A,k),med(faiss,k)) for k in (TR,TE,AU)])
hk10=arm(dec,'H_norev',seeds=tuple(range(1,11))); ll10=arm(dec,'lloyd25',seeds=tuple(range(1,11)))
show('HK vs lloyd (dec,10)',hk10,ll10,seeds=tuple(range(1,11)))
