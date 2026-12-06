import json, math, numpy as np
f='./results/2026-11-23_s4_synthetic_window/runs.jsonl'
runs=[json.loads(l) for l in open(f)]
print(len(runs), sorted(runs[0].keys()))
Ds=sorted({r['D'] for r in runs})
for D in Ds:
    ws=sorted({r['w'] for r in runs if r['D']==D})
    meds=[]
    for w in ws:
        sel=[r for r in runs if r['D']==D and r['w']==w]
        sf=[r['starved_frac'] for r in sel]
        meds.append(100*float(np.median(sf)))
        print(D,w,'seeds',[r['seed'] for r in sel],'starved_frac*100',[100*x for x in sf],'starved',[r['starved'] for r in sel])
    for i,m in enumerate(meds):
        if m<1:
            if i==0: wc=ws[0]
            else:
                x0,x1,y0=math.log(ws[i-1]),math.log(ws[i]),meds[i-1]
                wc=math.exp(x0+(1-y0)*(x1-x0)/(m-y0))
            break
    print('D',D,'W_c',repr(wc),'W_c/D',repr(wc/D))
