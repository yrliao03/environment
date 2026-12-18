import sys, pickle, time
sys.path.insert(0,".")
import pandas as pd, dfmodel as M
job=sys.argv[1]
cfg={
 'main':   dict(sample='B',drop_other=False,groups=('雨量','地形','地質'),repeats=5),
 'rain':   dict(sample='B',drop_other=False,groups=('雨量',),repeats=5),
 'sensA':  dict(sample='A',drop_other=False,groups=('雨量','地形','地質'),repeats=3),
 'sensOth':dict(sample='B',drop_other=True, groups=('雨量','地形','地質'),repeats=3),
}[job]
d=M.load('features.csv',cfg['sample'],cfg['drop_other'])
R,P,I,PAR=[],[],[],{}
for name,(est,grid) in M.model_specs(cfg['groups']).items():
    t=time.time()
    r,p,i,par=M.nested_cv(d,name,est,grid,repeats=cfg['repeats'],perm_groups=(job=='main'))
    R.append(r);P.append(p);I.append(i);PAR[name]=par
    print(job,name,f"{time.time()-t:.0f}s",flush=True)
pickle.dump(dict(R=pd.concat(R),P=pd.concat(P),I=pd.concat(I) if I else None,PAR=PAR,n=len(d),pos=int(d.y.sum())),open(f'results/{job}.pkl','wb'))
print(job,'DONE',flush=True)
