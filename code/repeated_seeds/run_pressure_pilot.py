import os
for v in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[v]='1'
import numpy as np, pandas as pd, argparse
from scipy.optimize import minimize
from scipy.optimize._numdiff import approx_derivative
from pathlib import Path
Q=np.array([1,2,3,1,1]); names=['Graded Sigma-Pi','Wrapped MLP','Ordinary MLP']
def load(path):
 d=pd.read_excel(path,sheet_name='Pressure drop data',header=1)
 X=d[['Liquid Density (ppg)','Liquid Viscosity (Cp)','Surface Tension (mN/m)','Liquid Superficial Velocity (ft/sec)','Gas Superficial Velocity (ft/sec)']].to_numpy(float)*[119.826427316,0.001,0.001,0.3048,0.3048]
 y=d['Pressure Drop (Psi)'].to_numpy(float)*6894.757293168; g=d['System'].to_numpy(str)
 assert X.shape==(1170,5) and np.isfinite(X).all() and np.isfinite(y).all() and len(np.unique(X,axis=0))==1170
 assert list(np.unique(g,return_counts=True)[1])==[234]*5
 return X,y,g
def prep(i,X):
 if i==1:
  r=np.max(abs(X)**(1/Q),axis=1); return X/np.where(r>0,r,1)[:,None]**Q,r**3
 return X,np.ones(len(X))
def model(i,p,X,m):
 if i==0:
  z=X[:,[0,3,4]]; mu=X[:,1]; sig=X[:,2]; a=p[:30].reshape(3,10); w=a[:,:9].reshape(3,3,3); alpha=a[:,9]
  v=np.einsum('ni,rki->nrk',z,w); prod=v.prod(axis=2); u=p[30:33]; beta,b,gamma=p[33:]; U=z@u
  y=prod@alpha+beta*b*mu*U+gamma*sig; J=np.empty((len(X),36)); j=J[:,:30].reshape(len(X),3,10)
  for k in range(3): j[:,:,3*k:3*k+3]=(v[:,:,(k+1)%3]*v[:,:,(k+2)%3]*alpha)[:,:,None]*z[:,None,:]
  j[:,:,9]=prod; J[:,30:33]=(beta*b*mu)[:,None]*z; J[:,33]=b*mu*U; J[:,34]=beta*mu*U; J[:,35]=sig
  return y,J
 W=p[:25].reshape(5,5); bias=p[25:30]; a=p[30:35]; c=p[35]; h=np.tanh(X@W.T+bias); dh=(1-h*h)*a*m[:,None]
 return m*(h@a+c),np.column_stack(((dh[:,:,None]*X[:,None,:]).reshape(len(X),25),dh,h*m[:,None],m))
def init(i,X,m,y,seed):
 p=np.random.default_rng(seed).normal(0,1/np.sqrt(5),36)
 if i==0: idx=[9,19,29,33,35]; p[34]=1
 else: idx=list(range(30,36))
 p[idx]=0; A=model(i,p,X,m)[1][:,idx]; p[idx]=np.linalg.solve(A.T@A+1e-6*np.eye(len(idx)),A.T@y); return p
def metrics(y,p):
 e=y-p; return dict(NMSE=np.sum(e**2)/np.sum(y**2),RMSE_Pa=np.sqrt(np.mean(e**2)),MAE_Pa=np.mean(abs(e)),R2=1-np.sum(e**2)/np.sum((y-y.mean())**2))
def run(path,seeds,out):
 X,y,g=load(path); out.mkdir(parents=True,exist_ok=True); print('Data:',X.shape, 'negative/zero:',sum(y<0),sum(y==0),flush=True)
 rows=[]; trials=[]; dilation=[]; preds=[]; splits=[]; weights={}
 for seed in seeds:
  rng=np.random.default_rng(seed); parts=[[],[],[]]
  for group in np.unique(g):
   idx=rng.permutation(np.flatnonzero(g==group))
   for a,b in zip(parts,[idx[:164],idx[164:199],idx[199:]]): a.extend(b)
  tr,va,te=map(np.array,parts); assert len(np.unique(np.r_[tr,va,te]))==1170
  for n,ids in zip(['train','validation','test'],parts): splits.extend(dict(seed=seed,row_index=j,partition=n,system=g[j]) for j in ids)
  sx=np.sqrt(np.mean(X[tr]**2,axis=0)); sy=np.sqrt(np.mean(y[tr]**2)); Z=X/sx; Y=y/sy; weights[f'scales_{seed}']=np.r_[sx,sy]
  for i,name in enumerate(names):
   A,m=prep(i,Z[tr]); B,n=prep(i,Z[va]); C,k=prep(i,Z[te]); cand=[]
   for restart in range(2):
    p0=init(i,A,m,Y[tr],100*seed+restart); assert p0.size==36
    if restart==0:
     J=model(i,p0,A[:7],m[:7])[1]; fd=approx_derivative(lambda p:model(i,p,A[:7],m[:7])[0],p0); assert np.max(abs(J-fd)/(1+abs(fd)))<1e-6
    for lam in [0.,1e-4,1e-2]:
     def obj(p):
      yh,J=model(i,p,A,m); e=yh-Y[tr]; return np.mean(e**2)+lam*(p@p),2*J.T@e/len(e)+2*lam*p
     res=minimize(obj,p0.copy(),jac=True,method='L-BFGS-B',options={'maxiter':2000,'ftol':1e-12,'gtol':1e-8,'maxls':40})
     v=np.mean((model(i,res.x,B,n)[0]-Y[va])**2); assert np.isfinite(v)
     trials.append(dict(seed=seed,model=name,restart=restart,lambda_=lam,validation_MSE=v,train_objective=res.fun,iterations=res.nit,success=res.success,message=res.message)); cand.append((v,restart,lam,res))
   v,restart,lam,res=min(cand,key=lambda x:x[0]); p=res.x; yh=model(i,p,C,k)[0]*sy; weights[f'{seed}_{name}']=p
   row=dict(seed=seed,model=name,parameters=len(p),lambda_=lam,restart=restart,validation_MSE=v,iterations=res.nit,success=res.success,**metrics(y[te],yh)); rows.append(row); print(row,flush=True)
   for j,yp in zip(te,yh): preds.append(dict(seed=seed,model=name,row_index=j,system=g[j],measured_Pa=y[j],predicted_Pa=yp))
   for t in [.5,1.,2.,4.]:
    E,l=prep(i,Z[te]*t**Q); yp=model(i,p,E,l)[0]*sy
    dilation.append(dict(seed=seed,model=name,t=t,NMSE=metrics(y[te]*t**3,yp)['NMSE'],relative_homogeneity_error=np.linalg.norm(yp-yh*t**3)/np.linalg.norm(yh*t**3)))
 for name,data in [('metrics',rows),('optimization_trials',trials),('dilation',dilation),('test_predictions',preds),('splits',splits)]: pd.DataFrame(data).to_csv(out/f'{name}.csv',index=False)
 np.savez(out/'weights_and_scales.npz',**weights)
 print(pd.DataFrame(trials).groupby('model').success.agg(['sum','count']),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser(); p.add_argument('workbook'); p.add_argument('--seeds',nargs='+',type=int,default=[42]); p.add_argument('--out',type=Path,default=Path('pressure_pilot_results')); a=p.parse_args(); run(a.workbook,a.seeds,a.out)
