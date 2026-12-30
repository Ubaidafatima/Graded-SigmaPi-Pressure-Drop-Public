from pathlib import Path
import pandas as pd,numpy as np
root=Path(__file__).resolve().parent
out=root/'summary';out.mkdir(exist_ok=True)
seeds=list(range(42,52)); runs=[root/'runs'/str(s) for s in seeds]
assert all((p/'metrics.csv').exists() for p in runs), 'Incomplete seeds'
m=pd.concat([pd.read_csv(p/'metrics.csv') for p in runs],ignore_index=True)
r=pd.read_csv(root/'diagnostic/metrics.csv'); a=pd.concat([m,r],ignore_index=True)
assert len(a)==40
p=a.pivot(index='seed',columns='model',values='NMSE'); p.to_csv(out/'NMSE_by_seed.csv')
a.to_csv(out/'all_model_metrics.csv',index=False)
a.groupby('model')[['NMSE','RMSE_Pa','MAE_Pa','R2']].agg(['mean','std']).to_csv(out/'mean_sd_metrics.csv')
p.sub(p['Graded Sigma-Pi'],axis=0).to_csv(out/'paired_NMSE_differences_vs_graded.csv')
t=pd.concat([pd.read_csv(p/'optimization_trials.csv') for p in runs],ignore_index=True);assert len(t)==180
t.to_csv(out/'neural_optimization_trials.csv',index=False)
b=pd.read_csv(root/'diagnostic/ols_bounds.csv'); g=t[(t.model=='Graded Sigma-Pi')&(t.lambda_==0)].groupby('seed').train_objective.min().rename('best_factor_unregularized_train_MSE');d=b.merge(g,on='seed'); d['factor_minus_OLS_train_MSE']=d.best_factor_unregularized_train_MSE-d.polynomial_OLS_train_MSE;d.to_csv(out/'factorization_diagnostic.csv',index=False)
m.groupby('model').success.agg(['sum','count']).to_csv(out/'selected_neural_convergence.csv')
dil=pd.concat([pd.read_csv(p/'dilation.csv') for p in runs]+[pd.read_csv(root/'diagnostic/dilation.csv')],ignore_index=True)
dil.to_csv(out/'all_dilation_metrics.csv',index=False);dil.groupby(['model','t']).NMSE.agg(['mean','std']).to_csv(out/'dilation_mean_sd.csv')
print(d.to_string(index=False)); print(a.groupby('model').NMSE.agg(['mean','std']))
