"""Nested LOFSO sensitivity: two iteration caps and two restart pools."""
import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import numpy as np, pandas as pd, argparse
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from run_pressure_pilot import load,prep,model,init,metrics,names
CAPS=(2000,4000); LAMS=(0.,1e-4,1e-2); POOLS=(2,4)
X=Y=G=None

def setup(path):
 global X,Y,G
 X,Y,G=load(path)

def fit(task):
 outer,inner,i,restart,lam,cap=task
 tr=np.flatnonzero((G!=outer)&(G!=inner)) if inner is not None else np.flatnonzero(G!=outer)
 ev=np.flatnonzero(G==(inner if inner is not None else outer))
 assert not np.intersect1d(tr,ev).size
 sx=np.sqrt(np.mean(X[tr]**2,axis=0)); sy=np.sqrt(np.mean(Y[tr]**2)); Z=X/sx; y=Y[tr]/sy
 A,m=prep(i,Z[tr]); E,k=prep(i,Z[ev]); p0=init(i,A,m,y,4200+restart)
 def obj(p):
  pred,J=model(i,p,A,m); e=pred-y; return np.mean(e**2)+lam*(p@p),2*J.T@e/len(e)+2*lam*p
 checkpoints={}; count=0
 def cb(p):
  nonlocal count
  count+=1
  if count==2000: checkpoints[2000]=p.copy()
 res=minimize(obj,p0,jac=True,method='L-BFGS-B',callback=cb,options={'maxiter':cap,'ftol':1e-12,'gtol':1e-8,'maxls':40})
 checkpoints[cap]=res.x.copy()
 rows=[]; preds=[]
 for b in CAPS:
  if b>cap:continue
  p=checkpoints.get(b,res.x); nit=min(b,res.nit); success=bool(res.success and res.nit<=b)
  yh=model(i,p,E,k)[0]*sy; f,j=obj(p)
  rows.append(dict(outer=outer,inner=inner or '',model=names[i],restart=restart,lambda_=lam,cap=b,iterations=nit,success=success,objective=f,gradient_inf=np.max(np.abs(j)),**metrics(Y[ev],yh)))
  if inner is None:
   preds.extend(dict(outer=outer,model=names[i],restart=restart,lambda_=lam,cap=b,row_index=int(j),measured_Pa=Y[j],predicted_Pa=yp) for j,yp in zip(ev,yh))
 return rows,preds

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('workbook');ap.add_argument('--out',default='results');ap.add_argument('--workers',type=int,default=4);ap.add_argument('--prior',required=True); a=ap.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);setup(a.workbook); groups=sorted(np.unique(G))
 prior=pd.read_csv(Path(a.prior)/'inner_trials.csv'); prior=prior[prior.model.isin(names)].copy();prior['cap']=2000
 tasks=[(o,v,i,r,l,4000) for o in groups for v in groups if v!=o for i in range(3) for r in range(4) for l in LAMS]
 tasks.sort(key=lambda x:(x[4]!=0,x[2]==0,x[4],x[3]))
 rows=[]
 with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(a.workbook,)) as ex:
  fs=[ex.submit(fit,t) for t in tasks]
  for n,f in enumerate(as_completed(fs),1):
   r,_=f.result();rows.extend(r)
   if n%40==0 or n==len(fs):
    print('inner',n,'/',len(fs),flush=True);pd.DataFrame(rows).to_csv(out/'inner_trials.csv',index=False)
 d=pd.DataFrame(rows); keys=['outer','inner','model','restart','lambda_','cap']; cmp=d[(d.cap==2000)&(d.restart<2)].merge(prior,on=keys,suffixes=('_new','_prior')); assert len(cmp)==360; print('baseline checkpoint max abs NMSE difference',abs(cmp.NMSE_new-cmp.NMSE_prior).max(),flush=True); cmp[keys+['NMSE_new','NMSE_prior']].to_csv(out/'baseline_check.csv',index=False)
 avg=d.groupby(['outer','model','cap','restart','lambda_'],as_index=False).agg(mean_inner_NMSE=('NMSE','mean'),n_folds=('NMSE','size'),converged=('success','sum'));assert (avg.n_folds==4).all();avg.to_csv(out/'inner_candidate_summary.csv',index=False)
 selections=[]
 for pool in POOLS:
  b=avg[avg.restart<pool].sort_values(['mean_inner_NMSE','restart','lambda_']).groupby(['outer','model','cap'],as_index=False).first();b['pool']=pool;selections.append(b)
 sel=pd.concat(selections,ignore_index=True);sel.to_csv(out/'selected_configs.csv',index=False)
 u=sel.groupby(['outer','model','restart','lambda_'],as_index=False).cap.max(); jobs=[(r.outer,None,names.index(r.model),int(r.restart),r.lambda_,int(r.cap)) for r in u.itertuples()]
 rr=[];pp=[]
 with ProcessPoolExecutor(max_workers=a.workers,initializer=setup,initargs=(a.workbook,)) as ex:
  for n,f in enumerate(as_completed([ex.submit(fit,j) for j in jobs]),1):
   r,p=f.result();rr.extend(r);pp.extend(p);print('outer',n,'/',len(jobs),flush=True)
 keys=['outer','model','restart','lambda_','cap']; df=sel.merge(pd.DataFrame(rr).drop(columns='inner'),on=keys,validate='many_to_one');df.to_csv(out/'outer_metrics.csv',index=False)
 sel.merge(pd.DataFrame(pp),on=keys,validate='many_to_many').to_csv(out/'test_predictions.csv',index=False)
 print(df.groupby(['cap','pool','model']).NMSE.agg(['mean','std']).to_string(),flush=True)
if __name__=='__main__':main()
