"""Verify archived predictions against the independently acquired source workbook.

The repository contains no observed pressure targets. This verifier joins
model predictions to original workbook rows in memory; it writes no targets.
"""
from pathlib import Path
import argparse
import hashlib
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1] / 'results'
MODELS=['Graded Sigma-Pi','Wrapped MLP','Ordinary MLP','Graded polynomial ridge']
EXPECTED_SHA256='5d9553d995a5d0c2ea87b8fb39667d45bb2f43ce28eed66fc41fabda6def7c77'

def load_source(workbook):
    if hashlib.sha256(workbook.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError('Source workbook checksum differs. Obtain the exact workbook described in data/README.md.')
    d=pd.read_excel(workbook,sheet_name='Pressure drop data',header=1)
    y=d['Pressure Drop (Psi)'].to_numpy(float)*6894.757293168
    systems=d['System'].to_numpy(str)
    assert y.shape==(1170,) and np.isfinite(y).all()
    assert np.unique(systems,return_counts=True)[1].tolist()==[234]*5
    return y,systems

def row_ids(df):
    ids=df.row_index.to_numpy()
    assert np.issubdtype(ids.dtype,np.integer) and ((ids>=0)&(ids<1170)).all()
    return ids

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('workbook',type=Path,help='Original supplementary workbook (not redistributed).')
args=parser.parse_args()
source_y,source_system=load_source(args.workbook.resolve(strict=True))
print('Source workbook checksum verified; targets loaded only in memory.')


def check_metrics(pred, metrics, keys, n_per):
    assert not pred.duplicated(keys + ['row_index']).any()
    records=[]
    for key,g in pred.groupby(keys,sort=False):
        assert len(g)==n_per
        y=source_y[row_ids(g)]; e=y-g.predicted_Pa.to_numpy()
        records.append(dict(zip(keys,key), computed_NMSE=(e@e)/(y@y),
            computed_RMSE_Pa=np.sqrt(np.mean(e**2)), computed_MAE_Pa=np.mean(np.abs(e)),
            computed_R2=1-(e@e)/np.sum((y-y.mean())**2)))
    merged=pd.DataFrame(records).merge(metrics,on=keys,validate='one_to_one')
    assert len(merged)==len(records)==len(metrics)
    for col in ['NMSE','RMSE_Pa','MAE_Pa','R2']:
        np.testing.assert_allclose(merged['computed_'+col],merged[col],rtol=2e-10,atol=2e-10)
    print(f'Checked {len(merged)} metric rows against saved predictions and independently obtained targets.')

w=ROOT/'repeated_seeds'; g=ROOT/'cross_system'; s=ROOT/'optimization_sensitivity'
splits=pd.read_csv(w/'runs/splits.csv')
assert len(splits)==11700 and not splits.duplicated(['seed','row_index']).any()
assert splits.seed.unique().tolist()==list(range(42,52))
assert np.array_equal(splits.system.to_numpy(),source_system[row_ids(splits)])
for _,fold in splits.groupby(['seed','system']):
    assert fold.partition.value_counts().to_dict()=={'train':164,'validation':35,'test':35}
w_pred=pd.concat([pd.read_csv(w/'runs/test_predictions.csv'),pd.read_csv(w/'diagnostic/predictions.csv')],ignore_index=True)
assert len(w_pred)==7000
checked=w_pred.merge(splits,on=['seed','row_index','system'],validate='many_to_one')
assert len(checked)==len(w_pred) and (checked.partition=='test').all()
wm=pd.read_csv(w/'summary/all_model_metrics.csv')
check_metrics(w_pred,wm,['seed','model'],175)
gp=pd.read_csv(g/'test_predictions.csv'); gm=pd.read_csv(g/'outer_metrics.csv')
assert len(gp)==4680 and len(pd.read_csv(g/'inner_trials.csv'))==480
membership=pd.read_csv(g/'row_system_membership.csv')
assert len(membership)==1170 and not membership.row_index.duplicated().any()
assert np.array_equal(membership.system.to_numpy(),source_system[row_ids(membership)])
checked=gp.merge(membership,on='row_index',validate='many_to_one')
assert len(checked)==len(gp) and (checked.outer==checked.system).all()
check_metrics(gp,gm,['outer','model'],234)
sp=pd.read_csv(s/'test_predictions.csv'); sm=pd.read_csv(s/'outer_metrics.csv')
assert len(sp)==14040 and len(pd.read_csv(s/'inner_trials.csv'))==1440
assert len(pd.read_csv(s/'baseline_check.csv'))==360
checked=sp.merge(membership,on='row_index',validate='many_to_one')
assert len(checked)==len(sp) and (checked.outer==checked.system).all()
check_metrics(sp,sm,['cap','pool','outer','model'],234)
for label,metrics in [('Within',wm),('Cross, original',gm),('Cross, expanded',sm[(sm.cap==4000)&(sm.pool==4)])]:
    mu=metrics.groupby('model').NMSE.mean().reindex(MODELS)
    print(label,mu.dropna().round(8).to_dict())
    if label=='Cross, expanded':
        for n in MODELS[1:3]:
            print(n,'mean NMSE reduction, %:',round(100*(1-mu[MODELS[0]]/mu[n]),2))
print('Archive verification passed. No model fitting or target-file creation was performed.')
