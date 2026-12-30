import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import numpy as np,pandas as pd,sys
from pathlib import Path
from itertools import combinations_with_replacement
from run_pressure_pilot import load,metrics,model,prep,Q
root=Path(__file__).resolve().parent
names=['rho','mu','sigma','vl','vg']
inds=list(combinations_with_replacement([0,3,4],3))+[(i,1) for i in [0,3,4]]+[(2,)]
features=['*'.join(names[i] for i in ind) for ind in inds]
def design(z): return np.column_stack([np.prod(z[:,ind],axis=1) for ind in inds])
assert len(inds)==14 and all(sum(Q[list(ind)])==3 for ind in inds)
def run(workbook):
 X,y,g=load(workbook); out=root/'diagnostic'; out.mkdir(exist_ok=True)
 allmetrics=[]; trials=[]; preds=[]; dilation=[]; bounds=[]; coef=[]; splits=[]
 for seed in range(42,52):
  rng=np.random.default_rng(seed); parts=[[],[],[]]
  for group in np.unique(g):
   idx=rng.permutation(np.flatnonzero(g==group))
   for a,b in zip(parts,[idx[:164],idx[164:199],idx[199:]]): a.extend(b)
  tr,va,te=map(np.array,parts); sx=np.sqrt(np.mean(X[tr]**2,axis=0)); sy=np.sqrt(np.mean(y[tr]**2)); Z=X/sx; Y=y/sy
  D=design(Z); scales=np.sqrt(np.mean(D[tr]**2,axis=0)); A=D/scales; B=A[tr]; candidates=[]
  for lam in [0.,1e-8,1e-6,1e-4,1e-2,1.]:
   if lam==0: p,_,rank,s=np.linalg.lstsq(B,Y[tr],rcond=None)
   else: p=np.linalg.solve(B.T@B/len(tr)+lam*np.eye(14),B.T@Y[tr]/len(tr))
   v=np.mean((A[va]@p-Y[va])**2); tm=np.mean((B@p-Y[tr])**2)
   trials.append(dict(seed=seed,model='Graded polynomial ridge',lambda_=lam,validation_MSE=v,train_MSE=tm)); candidates.append((v,lam,p,tm))
  v,lam,p,tm=min(candidates,key=lambda x:x[0]); yh=A[te]@p*sy
  allmetrics.append(dict(seed=seed,model='Graded polynomial ridge',parameters=14,lambda_=lam,validation_MSE=v,train_MSE=tm,**metrics(y[te],yh)))
  for name,c in zip(features,p/scales): coef.append(dict(seed=seed,monomial=name,coefficient=c))
  for j,yp in zip(te,yh): preds.append(dict(seed=seed,model='Graded polynomial ridge',row_index=j,system=g[j],measured_Pa=y[j],predicted_Pa=yp))
  for t in [.5,1.,2.,4.]:
   yp=design(Z[te]*t**Q)@(p/scales)*sy
   dilation.append(dict(seed=seed,model='Graded polynomial ridge',t=t,NMSE=metrics(y[te]*t**3,yp)['NMSE'],relative_homogeneity_error=np.linalg.norm(yp-yh*t**3)/np.linalg.norm(yh*t**3)))
  bounds.append(dict(seed=seed,polynomial_OLS_train_MSE=candidates[0][3],rank=rank,condition_number=s[0]/s[-1],ridge_train_MSE=tm))
 for name,rows in [('metrics',allmetrics),('trials',trials),('predictions',preds),('dilation',dilation),('ols_bounds',bounds),('coefficients',coef)]: pd.DataFrame(rows).to_csv(out/f'{name}.csv',index=False)
 print(pd.DataFrame(allmetrics).to_string(index=False))
 print(pd.DataFrame(bounds).to_string(index=False))
if __name__=='__main__': run(sys.argv[1])
