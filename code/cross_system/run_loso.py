import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import numpy as np, pandas as pd
from scipy.optimize import minimize
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import argparse
from run_pressure_pilot import load,prep,model,init,metrics,names,Q
from diagnose import design,features
RIDGE='Graded polynomial ridge'; MODELS=names+[RIDGE]
NLAMS=[0.,1e-4,1e-2]; RLAMS=[0.,1e-8,1e-6,1e-4,1e-2,1.]
BASE_SEED=4200

def fit_task(args):
 workbook,outer,inner,selected,out,maxiter=args
 X,y,g=load(workbook); tr=np.flatnonzero((g!=outer)&(g!=inner)) if inner is not None else np.flatnonzero(g!=outer)
 ev=np.flatnonzero(g==(inner if inner is not None else outer)); assert len(set(tr)&set(ev))==0
 sx=np.sqrt(np.mean(X[tr]**2,axis=0)); sy=np.sqrt(np.mean(y[tr]**2)); Z=X/sx; Y=y/sy
 rows=[]; preds=[]; dil=[]; weights={'scales':np.r_[sx,sy]}
 D=design(Z); ms=np.sqrt(np.mean(D[tr]**2,axis=0)); B=D[tr]/ms; p_ols,_,rank,sv=np.linalg.lstsq(B,Y[tr],rcond=None); ols=np.mean((B@p_ols-Y[tr])**2)
 for i,name in enumerate(MODELS):
  if i<3:
   A,m=prep(i,Z[tr]); E,k=prep(i,Z[ev]); configs=[(r,l) for r in range(2) for l in NLAMS] if selected is None else [(int(selected[name]['restart']),float(selected[name]['lambda_']))]
  else: configs=[(0,l) for l in RLAMS] if selected is None else [(0,float(selected[name]['lambda_']))]
  for r,l in configs:
   if i<3:
    p0=init(i,A,m,Y[tr],BASE_SEED+r)
    def obj(p):
     yh,J=model(i,p,A,m); e=yh-Y[tr]; return np.mean(e**2)+l*(p@p),2*J.T@e/len(e)+2*l*p
    res=minimize(obj,p0,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-12,'gtol':1e-8,'maxls':40})
    p=res.x; yh=model(i,p,E,k)[0]*sy; train_mse=np.mean((model(i,p,A,m)[0]-Y[tr])**2); nit=res.nit; success=res.success; msg=str(res.message); fun=res.fun
   else:
    p=p_ols if l==0 else np.linalg.solve(B.T@B/len(tr)+l*np.eye(14),B.T@Y[tr]/len(tr)); yh=(D[ev]/ms)@p*sy; train_mse=np.mean((B@p-Y[tr])**2); nit=0; success=True; msg='direct linear solve'; fun=train_mse+l*(p@p)
   assert np.isfinite(yh).all()
   rows.append(dict(outer=outer,inner=inner or '',model=name,restart=r,lambda_=l,n_train=len(tr),n_eval=len(ev),parameters=len(p),train_MSE_normalized=train_mse,train_objective=fun,iterations=nit,success=success,message=msg,**metrics(y[ev],yh)))
   if selected is not None:
    weights[name]=p if i<3 else p/ms
    for j,yp in zip(ev,yh): preds.append(dict(outer=outer,model=name,row_index=j,measured_Pa=y[j],predicted_Pa=yp))
    for t in [.5,1.,2.,4.]:
     if i<3:
      G,h=prep(i,Z[ev]*t**Q); yp=model(i,p,G,h)[0]*sy
     else: yp=design(Z[ev]*t**Q)@(p/ms)*sy
     dil.append(dict(outer=outer,model=name,t=t,NMSE=metrics(y[ev]*t**3,yp)['NMSE'],relative_homogeneity_error=np.linalg.norm(yp-yh*t**3)/max(np.linalg.norm(yh*t**3),1e-30)))
 bound=dict(outer=outer,inner=inner or '',polynomial_OLS_train_MSE=ols,rank=rank,condition_number=sv[0]/sv[-1])
 if selected is not None:
  idx=sorted(np.unique(g)).index(outer); np.savez(Path(out)/f'fold_{idx+1}_weights.npz',**weights)
 return rows,preds,dil,bound

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('workbook'); ap.add_argument('--out',default='results'); ap.add_argument('--workers',type=int,default=4); ap.add_argument('--maxiter',type=int,default=2000); args=ap.parse_args(); out=Path(args.out); out.mkdir(exist_ok=True,parents=True)
 X,y,g=load(args.workbook); groups=sorted(np.unique(g)); print('Systems:',groups,flush=True)
 pd.DataFrame({'row_index':np.arange(len(g)),'system':g}).to_csv(out/'row_system_membership.csv',index=False)
 innerrows=[]; bounds=[]
 with ProcessPoolExecutor(max_workers=args.workers) as ex:
  fs={ex.submit(fit_task,(args.workbook,o,i,None,out,args.maxiter)):(o,i) for o in groups for i in groups if i!=o}
  for f in as_completed(fs):
   rows,_,_,b=f.result(); innerrows.extend(rows); bounds.append(b); print('inner complete',fs[f],flush=True)
   pd.DataFrame(innerrows).to_csv(out/'inner_trials.csv',index=False)
 df=pd.DataFrame(innerrows); avg=df.groupby(['outer','model','restart','lambda_'],as_index=False).agg(mean_inner_NMSE=('NMSE','mean'),sd_inner_NMSE=('NMSE','std'),n_folds=('NMSE','size'),converged_fits=('success','sum')); assert (avg.n_folds==4).all()
 avg.to_csv(out/'inner_candidate_summary.csv',index=False)
 best=avg.sort_values(['mean_inner_NMSE','restart','lambda_']).groupby(['outer','model'],as_index=False).first(); best.to_csv(out/'selected_configs.csv',index=False)
 outerrows=[]; preds=[]; dil=[]
 with ProcessPoolExecutor(max_workers=args.workers) as ex:
  fs={ex.submit(fit_task,(args.workbook,o,None,best[best.outer==o].set_index('model').to_dict('index'),out,args.maxiter)):o for o in groups}
  for f in as_completed(fs):
   r,p,d,b=f.result(); outerrows.extend(r); preds.extend(p); dil.extend(d); bounds.append(b); print('outer complete',fs[f],flush=True)
 for nm,data in [('outer_metrics',outerrows),('test_predictions',preds),('dilation',dil),('polynomial_ols_bounds',bounds)]: pd.DataFrame(data).sort_values(['outer']+(['model'] if 'model' in data[0] else [])).to_csv(out/f'{nm}.csv',index=False)
 df=pd.DataFrame(outerrows); m=['NMSE','RMSE_Pa','MAE_Pa','R2']; df.groupby('model')[m].agg(['mean','std']).to_csv(out/'mean_sd.csv')
 p=pd.DataFrame(preds); pd.DataFrame([dict(model=n,**metrics(d.measured_Pa.to_numpy(),d.predicted_Pa.to_numpy())) for n,d in p.groupby('model')]).to_csv(out/'pooled_metrics.csv',index=False)
 print(df.pivot(index='outer',columns='model',values='NMSE').to_string(),flush=True); print(df.groupby('model')[m].agg(['mean','std']).to_string(),flush=True)
if __name__=='__main__':main()
