import json, statistics as st
B='./'
R=[json.loads(l) for l in open(B+'results/2026-11-23_landscape_certificate/runs.jsonl')]
res=json.load(open(B+'results/2026-11-23_landscape_certificate/resolution.json'))
k=16384; n=10**6
arms=['L_norev','lloyd25','L_rev','H_norev','Hartigan25','pisces','hmeans']
L=[r for r in R if r['version']=='lloyd20']; W=[r for r in R if r['version']=='raw']
print('codebooks lloyd20',len(L),'raw',len(W))
def rel(a,b): return 100*(a-b)/b
# set-up counts
nr=sum(len(r['rounds']) for r in R); npairs=sum(q['pairs'] for r in R for q in r['rounds'])
mx=max(q['pairs'] for r in R for q in r['rounds'])
und=sum(1 for r in R for q in r['rounds'] if q.get('undone'))
acc=sum(1 for r in R for q in r['rounds'] if not q.get('undone'))
print('rounds total',nr,'accepted',acc,'undone',und,'pairs total',npairs,'max pairs',mx)
npairs_acc=sum(q['pairs'] for r in R for q in r['rounds'] if not q.get('undone'))
print('pairs in accepted rounds',npairs_acc)
print('lloyd20 rounds',sum(len(r['rounds']) for r in L),'pairs',sum(q['pairs'] for r in L for q in r['rounds']))
# resolution
row=res['one_row_delta_median_over_F']
print('one row',repr(row),'x1e7',row*1e7,'F/k',1/k,'1e7/k',1e7/k,'lloyd step rel',res['lloyd_step_repeat_rel_F_diff'])
# barrier
bs={(r['arm'],r['seed']):r['curve'][-1]['b_seq'] for r in L}
bsw={(r['arm'],r['seed']):r['curve'][-1]['b_seq'] for r in W}
print('min b_seq lloyd20',min(bs.items(),key=lambda t:t[1]),'max',max(bs.items(),key=lambda t:t[1]))
print('min b_seq raw',min(bsw.items(),key=lambda t:t[1]),'max',max(bsw.items(),key=lambda t:t[1]))
mxb=max(bs.values()); print('max b_seq * k',mxb*k)
three=[v for (a,s),v in bs.items() if a in ('lloyd25','L_norev','Hartigan25')]
m3=max(three); print('max b_seq of lloyd25/L_norev/Hart',repr(m3),'rows',m3/row,'%F/k',100*m3*k)
# first move equals highest level for those three arms?
for r in L:
    if r['arm'] in ('lloyd25','L_norev','Hartigan25'):
        first_level=(r['rounds'][0]['level_seq']-r['F0'])/r['F0'] if r['rounds'] else None
        print('  ',r['arm'],r['seed'],'b_seq',r['curve'][-1]['b_seq'],'q1',r['q1']['P_ub_rel'],'first round level',first_level, 'round0 theta',r['rounds'][0]['theta'],'pairs',r['rounds'][0]['pairs'])
# training error gaps among medians of F0
F0={a:st.median([r['F0'] for r in L if r['arm']==a]) for a in arms}
print('F0 medians',F0)
g=[]
for i,a in enumerate(arms):
    for b in arms[i+1:]:
        g.append((100*abs(F0[a]-F0[b])/min(F0[a],F0[b]),100*abs(F0[a]-F0[b])/max(F0[a],F0[b]),a,b))
g.sort(); print('smallest gap',g[0],'largest',g[-1])
# depth
d={(r['arm'],r['seed']):100*r['curve'][-1]['d'] for r in L}
print('depth min',min(d.items(),key=lambda t:t[1]),'max',max(d.items(),key=lambda t:t[1]))
dm={a:st.median([d[(a,s)] for s in range(1,6)]) for a in arms}; print('depth medians',dm)
# d vs F_final consistency
for r in L[:2]:
    print('check d',r['curve'][-1]['d'],(r['F0']-r['F_final'])/r['F0'])
# d_L
dl={(r['arm'],r['seed']):100*r['d_L'] for r in L}
print('d_L max codebook',max(dl.items(),key=lambda t:t[1]))
dlm={a:st.median([dl[(a,s)] for s in range(1,6)]) for a in arms}; print('d_L medians',dlm)
# ratio d / b_seq
ratio={kk:(d[kk]/100)/bs[kk] for kk in bs}
print('min d/b_seq',min(ratio.items(),key=lambda t:t[1]))
# paired 3: lloyd25 towards L_rev
def get(a,s,v='lloyd20'): return [r for r in R if r['version']==v and r['arm']==a and r['seed']==s][0]
gc=[];gc2=[]
for s in range(1,6):
    A=get('lloyd25',s); Bv=get('L_rev',s)
    gc.append((A['F0']-A['F_final'])/(A['F0']-Bv['F0']))
    gc2.append((A['start']['train_mse']-A['end']['train_mse'])/(A['start']['train_mse']-Bv['start']['train_mse']))
print('gap closed lloyd25->L_rev F_final', st.median(gc), min(gc), max(gc)); print('  using train_mse', st.median(gc2), min(gc2), max(gc2))
# paired 4: end L_norev vs start L_rev
tr=[];ax=[];tr2=[]
for s in range(1,6):
    A=get('L_norev',s); Bv=get('L_rev',s)
    tr.append(rel(A['end']['train_mse'],Bv['start']['train_mse'])); ax.append(rel(A['end']['test_mse_aux'],Bv['start']['test_mse_aux']))
    tr2.append(rel(A['F_final'],Bv['F0']))
print('end L_norev vs start L_rev train',st.median(tr),min(tr),max(tr),'(F_final/F0:',st.median(tr2),')','aux',st.median(ax),min(ax),max(ax))
pm=[sum(q['pairs'] for q in get('L_norev',s)['rounds'] if not q.get('undone')) for s in range(1,6)]
print('pairs moved L_norev',pm,st.median(pm))
# aux change
au={(r['arm'],r['seed']):rel(r['end']['test_mse_aux'],r['start']['test_mse_aux']) for r in L}
print('aux all negative',all(v<0 for v in au.values()),'smallest improvement',max(au.items(),key=lambda t:t[1]),'largest',min(au.items(),key=lambda t:t[1]))
aum={a:st.median([au[(a,s)] for s in range(1,6)]) for a in arms}; print('aux medians',aum)
auw={(r['arm'],r['seed']):rel(r['end']['test_mse_aux'],r['start']['test_mse_aux']) for r in W}
print('raw aux: all neg',all(v<0 for v in auw.values()),max(auw.values()),min(auw.values()))
# Hartigan depth
hd=[d[('Hartigan25',s)] for s in range(1,6)]; print('Hartigan depth %',hd,'x k /100',[x/100*k for x in hd])
hb=[bs[('Hartigan25',s)] for s in range(1,6)]; print('Hartigan b_seq',hb)
# T2 ratios
P={a:st.median([r['q1']['P_ub_rel'] for r in L if r['arm']==a]) for a in arms}
print('P_ub medians',P,'ratios H_norev',P['H_norev']/P['lloyd25'],'Hart',P['Hartigan25']/P['lloyd25'])
# T7
inside=[(r['arm'],r['seed'],r['q1']['size'],r['q1']['size_quantile']) for r in L if r['q1']['size_quantile']<0.01]
print('inside 1%',len(inside),inside)
sz={a:st.median([r['q1']['size'] for r in L if r['arm']==a]) for a in arms}; print('median sizes',sz, 'n/k',n/k)
# e-means b_seq at theta 1e-5 per seed
for a in ['L_rev','H_norev','pisces','hmeans']:
    print(a,[(r['seed'],r['curve'][1]['b_seq'],r['curve'][2]['b_seq'],r['curve'][-1]['b_seq']) for r in L if r['arm']==a])
# pairs per round at theta 1e-5
for a in ['L_rev','H_norev','pisces','hmeans']:
    print(a,'pairs at 1e-5',[[q['pairs'] for q in r['rounds'] if q['theta']==1e-5] for r in L if r['arm']==a])
