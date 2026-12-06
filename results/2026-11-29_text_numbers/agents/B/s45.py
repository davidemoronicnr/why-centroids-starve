import json, statistics as st
R='./results'
K=16384; SEEDS=(1,2,3,4,5)
def load(f): return [json.loads(l) for l in open('%s/%s/runs.jsonl'%(R,f))]
def arm(rows,name,field='variant'):
    out={}
    for r in rows:
        if r.get(field)==name and r['seed'] in SEEDS:
            assert r['seed'] not in out; out[r['seed']]=r
    assert sorted(out)==list(SEEDS),(name,sorted(out)); return out
pct=lambda a,b:100.0*(a/b-1.0)
def paired(A,B,key):
    d=[pct(A[s][key],B[s][key]) for s in SEEDS]
    return st.median(d),min(d),max(d),d
TR,AU='train_mse','test_mse_aux'
for name in ('spacev','sift1m'):
    rows=load('2026-11-24_second_set_%s'%name)
    A={a:arm(rows,a) for a in ('lloyd25','L_rev','L_norev','H_norev','H_rev')}
    print('==',name)
    for a in ('lloyd25','L_norev','H_norev','L_rev','H_rev'):
        sv=[100*A[a][s]['final']['starved']/K for s in SEEDS]
        raw=[A[a][s]['final']['starved'] for s in SEEDS]
        rv=[A[a][s]['revivals']['total'] for s in SEEDS] if a.endswith('_rev') else None
        print(a,'starved raw',raw,'pct med %.6f min %.6f max %.6f'%(st.median(sv),min(sv),max(sv)),'revivals',rv, rv and st.median(rv))
    for lab,X,Y in (('emeans vs lloyd',A['L_rev'],A['lloyd25']),('HK vs emeans',A['H_norev'],A['L_rev'])):
        for key in (TR,AU):
            m,lo,hi,d=paired(X,Y,key)
            print(lab,key,'med %.6f min %.6f max %.6f'%(m,lo,hi),['%.6f'%x for x in d], 'all<0',all(x<0 for x in d))
    for a in ('L_norev','H_norev'):
        line=[]
        for u in (1,2,3,4,6,8,12,16,24,32,48):
            v=[100*next(c['starved'] for c in A[a][s]['checkpoints'] if c['u']==u)/K for s in SEEDS]
            line.append('%s: %.6f'%(u,st.median(v)))
        print(a,' '.join(line))
    # also check: does L_rev / H_norev differ under either rule after update 1
